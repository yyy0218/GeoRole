from mmdet3d.registry import MODELS

from .backbone import GeoRoleScanNetBase


@MODELS.register_module()
class GeoRoleScanNetHMaskBase(GeoRoleScanNetBase):
    """ScanNet detector that routes hierarchical evidence to mask formation."""

    def __init__(self, stage_dims=(80, 128, 192, 352, 640),
                 hierarchy_mask_memory=None,
                 hierarchy_mask_routing='mask_only', **kwargs):
        super().__init__(**kwargs)
        self.stage_dims = tuple(int(dim) for dim in stage_dims)
        self.hierarchy_mask_memory = (
            MODELS.build(hierarchy_mask_memory)
            if hierarchy_mask_memory is not None else None)
        self.hierarchy_mask_routing = str(hierarchy_mask_routing)
        if self.hierarchy_mask_routing not in ('mask_only', 'shared'):
            raise ValueError(
                'hierarchy_mask_routing must be mask_only or shared')
        if self.hierarchy_mask_routing == 'shared' \
                and self.hierarchy_mask_memory is None:
            raise ValueError(
                'shared hierarchy_mask_routing requires hierarchy_mask_memory')

    def _extract_hierarchy(self, batch_inputs_dict):
        return self.extract_backbone_point_features(
            batch_inputs_dict, return_hierarchy=True)

    def _build_memories(self, region_features, hierarchy, local_sp_masks):
        """Return the cross-attention memory and the mask feature source."""
        memory = region_features
        mask_memory = region_features
        if self.hierarchy_mask_memory is not None:
            mask_memory = self.hierarchy_mask_memory(
                region_features, hierarchy, local_sp_masks)
        if self.hierarchy_mask_routing == 'shared':
            memory = mask_memory
        return memory, mask_memory

    def _init_queries(self, memory, gt_instances=None):
        if gt_instances is None:
            return memory
        queries, gt_instances, _ = self._select_queries_with_indices(
            memory, gt_instances)
        return queries

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        global_sp, local_sp, batch_offsets, gt_instances = \
            self._collect_superpoints(batch_data_samples)
        point_features, _xyz, coord_losses, hierarchy = \
            self._extract_hierarchy(batch_inputs_dict)
        region_features = self._aggregate_superpoints(
            point_features, global_sp, batch_offsets)
        memory, mask_memory = self._build_memories(
            region_features, hierarchy, local_sp)
        queries = self._init_queries(memory, gt_instances)
        output = self.decoder(memory, queries, mask_memory=mask_memory)
        losses = self.criterion(output, gt_instances)
        return self._append_coord_loss(losses, coord_losses)

    def predict(self, batch_inputs_dict, batch_data_samples, **kwargs):
        global_sp, local_sp, batch_offsets, _ = \
            self._collect_superpoints(batch_data_samples)
        point_features, _xyz, _coord_losses, hierarchy = \
            self._extract_hierarchy(batch_inputs_dict)
        region_features = self._aggregate_superpoints(
            point_features, global_sp, batch_offsets)
        memory, mask_memory = self._build_memories(
            region_features, hierarchy, local_sp)
        queries = self._init_queries(memory)
        output = self.decoder(memory, queries, mask_memory=mask_memory)

        results = []
        for index, local_mask in enumerate(local_sp):
            local_mask = local_mask.to(device=region_features[index].device)
            results.extend(self.predict_by_feat(
                self._select_batch_item(output, index), local_mask))
        for data_sample, pred_pts_seg in zip(batch_data_samples, results):
            data_sample.pred_pts_seg = pred_pts_seg
        return batch_data_samples


def _mask_memory_config(stage_dims):
    return dict(
        type='HMaskMemory',
        stage_dims=stage_dims,
        base_dim=352,
        out_channels=352,
        fine_stages=(0, 1),
        init_gate=0.1)


@MODELS.register_module()
class GeoRoleScanNet(GeoRoleScanNetHMaskBase):
    """GeoRole: HMask mask features plus relation-biased query decoding."""

    def __init__(self, stage_dims=(80, 128, 192, 352, 640), **kwargs):
        kwargs.setdefault('hierarchy_mask_memory',
                          _mask_memory_config(stage_dims))
        super().__init__(stage_dims=stage_dims, **kwargs)
