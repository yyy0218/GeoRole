import torch
import torch.nn as nn
from mmdet3d.registry import MODELS
from torch_scatter import scatter_mean


def _pool_stage_to_superpoints(stage, projection, superpoints):
    num_sp = int(superpoints.max().item()) + 1
    point_features = projection(stage['features'])[stage['raw_to_stage']]
    return scatter_mean(point_features, superpoints, dim=0, dim_size=num_sp)


@MODELS.register_module()
class HMaskMemory(nn.Module):
    """Add fine backbone stage evidence to superpoint-domain mask memory."""

    def __init__(self, stage_dims, base_dim=352, out_channels=352,
                 fine_stages=(0, 1), init_gate=0.1):
        super().__init__()
        self.stage_dims = tuple(int(dim) for dim in stage_dims)
        self.fine_stages = tuple(int(stage) for stage in fine_stages)
        self.base_proj = nn.Linear(base_dim, out_channels)
        self.projections = nn.ModuleDict({
            str(stage): nn.Linear(self.stage_dims[stage], out_channels)
            for stage in self.fine_stages
        })
        self.gates = nn.Parameter(
            torch.full((len(self.fine_stages),), float(init_gate)))
        self.out_norm = nn.LayerNorm(out_channels)
        self._stage_evidence_mode = 'correct'
        self._stage_evidence_index = 1

    def configure_stage_evidence_intervention(
            self, mode='correct', stage_index=1):
        """Configure an inference-only intervention on pooled stage evidence."""
        mode = str(mode).lower()
        if mode not in ('correct', 'zero'):
            raise ValueError(f'unknown stage evidence mode: {mode}')
        stage_index = int(stage_index)
        if stage_index not in self.fine_stages:
            raise ValueError(
                f'stage {stage_index} is not used by HMask: {self.fine_stages}')
        self._stage_evidence_mode = mode
        self._stage_evidence_index = stage_index
        return dict(mode=mode, stage_index=stage_index)

    def _intervene_stage_evidence(self, pooled, stage_index):
        if stage_index != self._stage_evidence_index \
                or self._stage_evidence_mode == 'correct':
            return pooled
        if self.training:
            raise RuntimeError(
                'stage evidence interventions are restricted to evaluation')
        return torch.zeros_like(pooled)

    def forward(self, base_superpoints, hierarchy, superpoints):
        outputs = []
        for base, scene, sp_mask in zip(
                base_superpoints, hierarchy, superpoints):
            sp_mask = sp_mask.to(device=base.device).long()
            fused = self.base_proj(base)
            for gate, stage_idx in zip(self.gates, self.fine_stages):
                pooled = _pool_stage_to_superpoints(
                    scene['stages'][stage_idx],
                    self.projections[str(stage_idx)],
                    sp_mask)
                pooled = self._intervene_stage_evidence(pooled, stage_idx)
                fused = fused + gate.tanh() * pooled
            outputs.append(self.out_norm(fused))
        return outputs
