import torch
import torch.nn as nn
from mmdet3d.registry import MODELS

from .hmask_decoder import HMaskQueryDecoder


class MaskRelationSelfAttentionLayer(nn.Module):
    """Query self-attention with learned mask overlap and containment bias."""

    def __init__(self, d_model, num_heads, dropout,
                 relation_hidden_dim=32, init_scale=0.1,
                 feature_mode='full'):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.relation_mlp = nn.Sequential(
            nn.Linear(3, int(relation_hidden_dim)),
            nn.GELU(),
            nn.Linear(int(relation_hidden_dim), 1))
        self.relation_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.feature_mode = str(feature_mode)
        if self.feature_mode not in ('full', 'iou_only'):
            raise ValueError(
                'MaskRelation feature_mode must be full or iou_only')

    def _relation_features(self, mask_logits):
        """Symmetric soft overlap and the two directional containment ratios."""
        probability = mask_logits.detach().sigmoid()
        intersection = probability @ probability.transpose(0, 1)
        area = probability.sum(dim=1).clamp_min(1e-6)
        union = area[:, None] + area[None, :] - intersection
        features = torch.stack([
            intersection / union.clamp_min(1e-6),
            intersection / area[:, None],
            intersection / area[None, :],
        ], dim=-1)
        if self.feature_mode == 'iou_only':
            features = torch.cat([
                features[..., :1], torch.zeros_like(features[..., 1:])
            ], dim=-1)
        return features

    def _relation_bias(self, mask_logits):
        features = self._relation_features(mask_logits)
        return self.relation_scale.tanh() * \
            self.relation_mlp(features).squeeze(-1)

    def forward(self, queries, pred_masks):
        outputs = []
        for query, pred_mask in zip(queries, pred_masks):
            bias = self._relation_bias(pred_mask).to(dtype=query.dtype)
            update, _ = self.attn(query, query, query, attn_mask=bias)
            outputs.append(self.norm(self.dropout(update) + query))
        return outputs


@MODELS.register_module()
class GeoRoleQueryDecoder(HMaskQueryDecoder):
    """Use current mask relations in every decoder self-attention layer."""

    def __init__(self, relation_hidden_dim=32, relation_init_scale=0.1,
                 relation_feature_mode='full', **kwargs):
        d_model = int(kwargs['d_model'])
        num_heads = int(kwargs['num_heads'])
        dropout = float(kwargs['dropout'])
        super().__init__(**kwargs)
        self.self_attn_layers = nn.ModuleList([
            MaskRelationSelfAttentionLayer(
                d_model, num_heads, dropout,
                relation_hidden_dim, relation_init_scale,
                relation_feature_mode)
            for _ in range(len(self.cross_attn_layers))])

    def forward_iter_pred(self, memory, queries, mask_memory=None):
        projected_memory = [self.input_proj(value) for value in memory]
        mask_source = mask_memory if mask_memory is not None else memory
        mask_feats = [self.x_mask(value) for value in mask_source]
        queries = self._get_queries(queries, len(mask_feats))

        cls_preds, sem_preds, pred_scores, pred_masks = [], [], [], []
        cls_pred, sem_pred, pred_score, pred_mask, attn_masks = \
            self._forward_head(queries, mask_feats, last_flag=False)
        cls_preds.append(cls_pred)
        sem_preds.append(sem_pred)
        pred_scores.append(pred_score)
        pred_masks.append(pred_mask)

        num_layers = len(self.cross_attn_layers)
        for layer_idx in range(num_layers):
            queries = self.cross_attn_layers[layer_idx](
                projected_memory, queries, attn_masks)
            queries = self.self_attn_layers[layer_idx](
                queries, pred_masks[-1])
            queries = self.ffn_layers[layer_idx](queries)
            last_flag = layer_idx == num_layers - 1
            cls_pred, sem_pred, pred_score, pred_mask, attn_masks = \
                self._forward_head(queries, mask_feats, last_flag=last_flag)
            cls_preds.append(cls_pred)
            sem_preds.append(sem_pred)
            pred_scores.append(pred_score)
            pred_masks.append(pred_mask)

        aux_outputs = [
            dict(cls_preds=cls_pred, sem_preds=sem_pred,
                 masks=masks, scores=scores)
            for cls_pred, sem_pred, scores, masks in zip(
                cls_preds[:-1], sem_preds[:-1],
                pred_scores[:-1], pred_masks[:-1])
        ]
        output = dict(
            cls_preds=cls_preds[-1],
            sem_preds=sem_preds[-1],
            masks=pred_masks[-1],
            scores=pred_scores[-1],
            aux_outputs=aux_outputs)
        if self.return_query_features:
            output['query_features'] = [
                self.out_norm(query) for query in queries]
        return output
