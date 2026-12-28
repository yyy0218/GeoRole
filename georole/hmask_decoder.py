from mmdet3d.registry import MODELS

from .base_decoder import ScanNetQueryDecoder


@MODELS.register_module()
class HMaskQueryDecoder(ScanNetQueryDecoder):
    """Query decoder that reads mask features from a dedicated memory."""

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
            queries = self.self_attn_layers[layer_idx](queries)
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

    def forward_simple(self, memory, queries, mask_memory=None):
        original = self.iter_pred
        self.iter_pred = True
        try:
            output = self.forward_iter_pred(memory, queries, mask_memory)
        finally:
            self.iter_pred = original
        output.pop('aux_outputs', None)
        return output

    def forward(self, memory, queries=None, mask_memory=None):
        if self.iter_pred:
            return self.forward_iter_pred(memory, queries, mask_memory)
        return self.forward_simple(memory, queries, mask_memory)
