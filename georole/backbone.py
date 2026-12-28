import torch
from torch_scatter import scatter_mean

from mmdet3d.models import Base3DDetector
from mmdet3d.registry import MODELS

from .backbone_ops import (
    GeoRoleBackboneAdapter, build_scannet_backbone_config)
from .base_model import (
    ScanNetOneFormer3DMixin, get_gt_inst_masks, get_gt_semantic_masks)


@MODELS.register_module()
class GeoRoleScanNetBase(ScanNetOneFormer3DMixin, Base3DDetector):
    """ScanNet model built on the hierarchical point backbone."""

    def __init__(self,
                 num_classes,
                 query_thr,
                 decoder,
                 criterion,
                 num_semantic_classes=None,
                 geom_config=None,
                 geom_pretrained=None,
                 strict_backbone_pretrained=False,
                 geom_output_stages=None,
                 coord_loss_weight=0.1,
                 train_cfg=None,
                 test_cfg=None,
                 data_preprocessor=None,
                 init_cfg=None,
                 **kwargs):
        super(Base3DDetector, self).__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        if geom_config is None or isinstance(geom_config, dict):
            geom_config = build_scannet_backbone_config(**(geom_config or {}))
        self.backbone = GeoRoleBackboneAdapter(
            geom_config,
            dataset='scannet',
            pretrained=geom_pretrained,
            strict_pretrained=strict_backbone_pretrained,
            output_stages=geom_output_stages)
        self.decoder = MODELS.build(decoder)
        self.criterion = MODELS.build(criterion)
        self.num_classes = num_classes
        self.num_semantic_classes = (
            num_semantic_classes
            if num_semantic_classes is not None
            else getattr(self.decoder, 'num_semantic_classes', num_classes))
        self.query_thr = query_thr
        self.coord_loss_weight = coord_loss_weight
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    def _forward(*args, **kwargs):
        """Implement abstract method of Base3DDetector."""
        pass

    @staticmethod
    def _select_batch_item(out, index):
        selected = {}
        for key, value in out.items():
            if key == 'aux_outputs':
                selected[key] = [
                    {k: [v[index]] if isinstance(v, list) else v
                     for k, v in aux.items()}
                    for aux in value
                ]
            elif isinstance(value, list):
                selected[key] = [value[index]]
            else:
                selected[key] = value
        return selected

    @staticmethod
    def _collect_superpoints(batch_data_samples):
        batch_offsets = [0]
        superpoint_bias = 0
        sp_gt_instances = []
        sp_pts_masks = []
        local_sp_pts_masks = []
        for data_sample in batch_data_samples:
            sp_pts_mask = data_sample.gt_pts_seg.sp_pts_mask.long()
            local_sp_pts_masks.append(sp_pts_mask)
            sp_pts_masks.append(sp_pts_mask + superpoint_bias)
            superpoint_bias += int(sp_pts_mask.max().item()) + 1
            batch_offsets.append(superpoint_bias)
            sp_gt_instances.append(data_sample.gt_instances_3d)
        return (
            torch.hstack(sp_pts_masks),
            local_sp_pts_masks,
            batch_offsets,
            sp_gt_instances)

    @staticmethod
    def _aggregate_superpoints(point_features, sp_pts_masks, batch_offsets):
        device = point_features[0].device
        sp_pts_masks = sp_pts_masks.to(device=device)
        point_features = torch.cat(point_features, dim=0)
        sp_features = scatter_mean(
            point_features, sp_pts_masks, dim=0, dim_size=batch_offsets[-1])
        out = []
        for i in range(len(batch_offsets) - 1):
            out.append(sp_features[batch_offsets[i]:batch_offsets[i + 1]])
        return out

    def _append_coord_loss(self, losses, coord_losses):
        coord_losses = [loss for loss in coord_losses if loss is not None]
        if coord_losses and self.coord_loss_weight > 0:
            losses['loss_backbone_coord'] = (
                torch.stack(coord_losses).mean() * self.coord_loss_weight)
        return losses

    def extract_backbone_point_features(self, batch_inputs_dict,
                                    return_hierarchy=False):
        if 'geom_xyz' in batch_inputs_dict:
            return self.backbone.forward_batch(
                batch_inputs_dict['geom_xyz'],
                batch_inputs_dict['geom_features'],
                batch_inputs_dict['geom_indices'],
                batch_inputs_dict.get('geom_pts'),
                return_hierarchy=return_hierarchy)
        if return_hierarchy:
            raise ValueError(
                'The backbone hierarchy requires collated geom_xyz inputs')
        return self.backbone(batch_inputs_dict['points'])

    def extract_feat(self, batch_inputs_dict, sp_pts_masks, batch_offsets,
                     return_sp_xyz=False, gt_instances=None,
                     return_hierarchy=False):
        geom_output = self.extract_backbone_point_features(
            batch_inputs_dict, return_hierarchy=return_hierarchy)
        if return_hierarchy:
            point_features, xyzs, coord_losses, hierarchy = geom_output
        else:
            point_features, xyzs, coord_losses = geom_output
        x = self._aggregate_superpoints(
            point_features, sp_pts_masks, batch_offsets)
        if return_sp_xyz:
            sp_xyz = self._aggregate_superpoints(
                xyzs, sp_pts_masks, batch_offsets)
            result = (x, coord_losses, sp_xyz)
        else:
            result = (x, coord_losses)
        if return_hierarchy:
            return (*result, hierarchy)
        return result

    def _select_queries_with_indices(self, x, gt_instances):
        queries = []
        query_indices = []
        for i in range(len(x)):
            if self.query_thr < 1:
                n = (1 - self.query_thr) * torch.rand(1) + self.query_thr
                n = (n * len(x[i])).int()
                ids = torch.randperm(len(x[i]))[:n].to(x[i].device)
                queries.append(x[i][ids])
                query_indices.append(ids)
                gt_instances[i].query_masks = gt_instances[i].sp_masks[:, ids]
            else:
                queries.append(x[i])
                query_indices.append(None)
                gt_instances[i].query_masks = gt_instances[i].sp_masks
        return queries, gt_instances, query_indices

    get_gt_semantic_masks = staticmethod(get_gt_semantic_masks)
    get_gt_inst_masks = staticmethod(get_gt_inst_masks)
