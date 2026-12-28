from importlib import import_module
from pathlib import Path
import os
import sys
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F


_DEFAULT_BACKBONE_ROOT = Path(__file__).resolve().parents[2] / 'backbone'
# GeoRole adds HMask and MaskRelation on top of a hierarchical point
# backbone that is maintained as a separate package. The two environment
# variables below are the only binding to it.
BACKBONE_ROOT = Path(os.environ.get(
    'GEOROLE_BACKBONE_ROOT', _DEFAULT_BACKBONE_ROOT)).expanduser().resolve()
BACKBONE_PACKAGE = os.environ.get('GEOROLE_BACKBONE_PACKAGE', 'backbone3d')

_BACKBONE_HELP = (
    'GeoRole needs the hierarchical backbone package, which is released '
    'together with the full code. Expected it at {root}. Set '
    'GEOROLE_BACKBONE_ROOT to its checkout and GEOROLE_BACKBONE_PACKAGE to '
    'its import name.')


def _ensure_backbone_on_path():
    """Put the external backbone package on sys.path."""
    if not BACKBONE_ROOT.is_dir():
        raise ImportError(_BACKBONE_HELP.format(root=BACKBONE_ROOT))
    if str(BACKBONE_ROOT) not in sys.path:
        sys.path.insert(0, str(BACKBONE_ROOT))


def _backbone_module(suffix):
    """Import a submodule of the external backbone package."""
    _ensure_backbone_on_path()
    return import_module('%s.%s' % (BACKBONE_PACKAGE, suffix))


def _backbone_stats_dir(dataset):
    """Directory holding the backbone coordinate statistics of a dataset."""
    return BACKBONE_ROOT / BACKBONE_PACKAGE / 'datasets' / dataset / 'stats'


class _SingletonSafeBatchNorm1d(nn.BatchNorm1d):
    """Use frozen statistics for a genuinely singleton training input.

    Hierarchical voxelization can produce one token for a very small or
    degenerate source scene even when the raw point axis is non-empty.  The
    backbone uses BatchNorm1d, which raises on that input in training
    mode.  Keeping the same parameters/state-dict layout and falling back to
    running statistics only for this case preserves normal BN behavior while
    keeping training robust to such scenes.
    """

    def forward(self, input):  # noqa: A002 - mirrors torch BatchNorm API
        if self.training and input.ndim >= 2:
            elements_per_channel = input.numel() // input.shape[1]
            if elements_per_channel < 2:
                return F.batch_norm(
                    input, self.running_mean, self.running_var,
                    self.weight, self.bias, False, self.momentum, self.eps)
        return super().forward(input)


def _make_singleton_safe_batchnorm(module):
    """Recursively replace encoder BatchNorm1d modules in place."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm1d) \
                and not isinstance(child, _SingletonSafeBatchNorm1d):
            replacement = _SingletonSafeBatchNorm1d(
                child.num_features, child.eps, child.momentum,
                child.affine, child.track_running_stats)
            replacement.load_state_dict(child.state_dict())
            replacement.train(child.training)
            setattr(module, name, replacement)
        else:
            _make_singleton_safe_batchnorm(child)


def _load_backbone_classes():
    module = _backbone_module('encoder')
    return module.BackboneConfig, module.BackboneEncoder


def _load_neighbourhood_ops():
    ops = _backbone_module('ops')
    return KDTree, grid_subsampling, grid_subsampling_test


def build_scannet_backbone_config(
        ks=(24, 32, 32, 32, 32),
        grid_sizes=(0.02, 0.04, 0.08, 0.16, 0.32),
        depths=(4, 4, 4, 8, 8),
        dims=(80, 128, 192, 352, 640),
        head_dim=352,
        bn_momentum=0.02,
        mlp_ratio=2,
        use_cp=False,
        use_local_geometry=True,
        use_normal_encoding=True,
        cor_std=(1.6, 3.0, 5.7, 11.2, 21.5)):
    """Build the ScanNetV2 backbone configuration."""
    BackboneConfig, _ = _load_backbone_classes()
    config = BackboneConfig(
        dims=list(dims),
        depths=list(depths),
        ks=list(ks),
        head_dim=head_dim,
        bn_momentum=bn_momentum,
        mlp_ratio=mlp_ratio,
        use_cp=use_cp,
        use_local_geometry=use_local_geometry,
        use_normal_encoding=use_normal_encoding,
        cor_std=list(cor_std),
        act=nn.GELU)
    config.grid_sizes = list(grid_sizes)
    # The first two stages always initialize local coordinate kernels from
    # statistics, including the use_local_geometry=False control. That flag changes the
    # forward aggregation path; it does not remove LAP coordinate parameters.
    dist_dir = _backbone_stats_dir('scannetv2')
    config.all_dist = torch.load(dist_dir / 'dist1.pt')
    config.all_dist0 = torch.load(dist_dir / 'dist0.pt')
    return config


def compute_hierarchy_indices(xyz, grid_sizes, ks, subsample_pick=None):
    """Compute the hierarchical KNN and subsampling indices of the backbone.

    ``subsample_pick`` is reserved for deterministic evaluation.  Training
    keeps the random representative selection of the backbone when it is None.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f'Expected xyz with shape (N, 3), got {tuple(xyz.shape)}')
    if xyz.shape[0] == 0:
        raise ValueError('Cannot build a hierarchy for an empty point cloud')

    xyz_cpu = xyz.detach().float().cpu().contiguous()
    indices = []
    KDTree, grid_subsampling, grid_subsampling_test = _load_neighbourhood_ops()
    if subsample_pick is not None:
        if isinstance(subsample_pick, bool) or not isinstance(
                subsample_pick, int) or subsample_pick < 0:
            raise ValueError('subsample_pick must be a non-negative integer')

    # Preserve each configured K width even when very small inputs have fewer
    # points than the requested neighborhood size.
    target_ks = list(ks)
    reversed_grid_sizes = list(grid_sizes)[::-1]
    reversed_ks = list(target_ks)[::-1]

    def recurse_with_targets(level_xyz, reversed_grid_sizes, reversed_ks,
                             reversed_target_ks, full_xyz=None):
        first = full_xyz is None
        last = len(reversed_ks) == 1
        grid_size = reversed_grid_sizes.pop()
        if first:
            full_xyz = level_xyz
        else:
            min_points = max(int(reversed_target_ks[-1]), 1)
            if level_xyz.shape[0] > min_points:
                if subsample_pick is None:
                    sub_indices = grid_subsampling(level_xyz, grid_size)
                else:
                    sub_indices = grid_subsampling_test(
                        level_xyz, grid_size, pick=subsample_pick)
                if sub_indices.numel() == 0:
                    sub_indices = torch.arange(
                        min(level_xyz.shape[0], min_points), dtype=torch.long)
            else:
                sub_indices = torch.arange(level_xyz.shape[0], dtype=torch.long)
            sub_indices = sub_indices.long().clamp_(0, level_xyz.shape[0] - 1)
            level_xyz = level_xyz[sub_indices]
            indices.append(sub_indices)

        target_k = int(reversed_target_ks.pop())
        k = min(int(reversed_ks.pop()), level_xyz.shape[0])
        knn = KDTree(level_xyz).knn(level_xyz, k, False)[0].long()
        if k < target_k:
            pad = knn[:, -1:].expand(-1, target_k - k)
            knn = torch.cat([knn, pad], dim=1)
        indices.append(knn)

        kdt = KDTree(level_xyz)
        if not last:
            recurse_with_targets(
                level_xyz, reversed_grid_sizes, reversed_ks,
                reversed_target_ks, full_xyz)

        if not first:
            back_knn = kdt.knn(full_xyz, 1, False)[0].squeeze(-1).long()
            indices.append(back_knn)

    recurse_with_targets(
        xyz_cpu, reversed_grid_sizes, reversed_ks, list(target_ks)[::-1])
    return [idx.to(device=xyz.device) for idx in indices]


def prepare_backbone_scene(points, grid_sizes=(0.04, 0.08, 0.16, 0.32),
                           ks=(24, 32, 32, 32), dataset='scannet',
                       color_scale=None, height_scale=None,
                       coord_scale=None):
    """Prepare a point tensor for the hierarchical backbone encoder."""
    points = points.tensor if hasattr(points, 'tensor') else points
    if points.ndim != 2 or points.shape[1] < 6:
        raise ValueError(
            f'Expected points with at least xyzrgb columns, got {tuple(points.shape)}')

    dataset = dataset.lower()
    xyz = points[:, :3].float()
    rgb = points[:, 3:6].float()
    xyz = xyz - xyz.min(dim=0)[0]

    if dataset in ('scannet', 'scannetv2'):
        color_scale = 250.0 if color_scale is None else color_scale
        height_scale = 2.6 if height_scale is None else height_scale
        coord_scale = 60.0 if coord_scale is None else coord_scale
        if points.shape[1] >= 9:
            normals = points[:, 6:9].float()
        else:
            normals = torch.zeros_like(xyz)
        rgb = rgb / color_scale
        height = xyz[:, 2:] / height_scale
        features = torch.cat([rgb, height, normals], dim=1)
    else:
        raise ValueError(f'Unsupported backbone dataset preset: {dataset}')

    indices = compute_hierarchy_indices(xyz, grid_sizes, ks)
    return SimpleNamespace(
        xyz=xyz * coord_scale,
        features=features,
        indices=indices[::-1],
        pts=None)


class GeoRoleBackboneAdapter(torch.nn.Module):
    """Thin wrapper around the external hierarchical backbone encoder."""

    def __init__(self, geom_config=None, dataset='scannet', pretrained=None,
                 strict_pretrained=False, output_stages=None):
        super().__init__()
        if geom_config is None:
            geom_config = build_scannet_backbone_config()
        _, BackboneEncoder = _load_backbone_classes()
        self.config = geom_config
        self.dataset = dataset
        self.grid_sizes = list(getattr(geom_config, 'grid_sizes',
                                       [0.04, 0.08, 0.16, 0.32]))
        self.ks = list(geom_config.ks)
        self.encoder = BackboneEncoder(geom_config)
        _make_singleton_safe_batchnorm(self.encoder)
        self.output_stages = None if output_stages is None else tuple(
            int(stage) for stage in output_stages)
        if self.output_stages not in (None, (0,)):
            raise ValueError(
                'GeoRoleBackboneAdapter currently supports only the full '
                'hierarchical output or output_stages=(0,)')
        if pretrained:
            self.load_pretrained(pretrained, strict=strict_pretrained)

    @property
    def output_dim(self):
        return self.encoder.output_dim

    def prepare_scene(self, points):
        return prepare_backbone_scene(
            points, self.grid_sizes, self.ks, dataset=self.dataset)

    def load_pretrained(self, pretrained, strict=False):
        checkpoint = torch.load(pretrained, map_location='cpu')
        if isinstance(checkpoint, dict):
            for key in ('encoder', 'backbone', 'model', 'state_dict'):
                value = checkpoint.get(key)
                if isinstance(value, dict):
                    checkpoint = value
                    break
        if any(key.startswith('module.') for key in checkpoint):
            checkpoint = {
                key.removeprefix('module.'): value
                for key, value in checkpoint.items()
            }
        missing, unexpected = self.encoder.load_state_dict(
            checkpoint, strict=strict)
        if missing or unexpected:
            print(
                '[GeoRoleBackboneAdapter] loaded pretrained with '
                f'{len(missing)} missing and {len(unexpected)} unexpected keys')

    def forward_scene(self, points, return_hierarchy=False):
        scene = self.prepare_scene(points)
        if not return_hierarchy:
            features, coord_loss = self._forward_encoder(
                scene.xyz, scene.features, scene.indices, scene.pts)
            return features, scene.xyz, coord_loss

        features, coord_loss, geom_pack = self._forward_encoder(
            scene.xyz, scene.features, scene.indices, scene.pts,
            return_geom_pack=True)
        depth = len(self.grid_sizes)
        counts = []
        for stage in range(depth):
            key = f'stage{stage}_geo_feat_raw'
            if key not in geom_pack:
                raise ValueError(f'Missing hierarchy tensor {key}')
            counts.append(int(geom_pack[key].shape[0]))
        pts = torch.as_tensor(
            counts, dtype=torch.long, device=scene.xyz.device).unsqueeze(1)
        hierarchy = self.split_hierarchy_pack(
            geom_pack, scene.indices[::-1], pts,
            raw_features=scene.features)[0]
        return features, scene.xyz, coord_loss, hierarchy

    def _forward_encoder(self, xyz, features, indices, pts_list,
                         return_geom_pack=False):
        if getattr(self, 'output_stages', None) is None:
            if return_geom_pack:
                return self.encoder(
                    xyz, features, indices, pts_list,
                    return_geom_pack=True)
            return self.encoder(xyz, features, indices, pts_list)

        stage_outputs = []

        def capture_stage0(_module, _inputs, output):
            stage_outputs.append(output)

        handle = self.encoder.stage.drop.register_forward_hook(capture_stage0)
        try:
            result = self.encoder(
                xyz, features, indices, pts_list,
                return_geom_pack=return_geom_pack)
        finally:
            handle.remove()
        if len(stage_outputs) != 1:
            raise RuntimeError(
                'Expected exactly one Stage0 decoder-visible output, got '
                f'{len(stage_outputs)}')
        result = list(result)
        result[0] = stage_outputs[0]
        return tuple(result)

    def forward(self, points_list):
        features, xyzs, coord_losses = [], [], []
        for points in points_list:
            scene_features, scene_xyz, coord_loss = self.forward_scene(points)
            features.append(scene_features)
            xyzs.append(scene_xyz)
            coord_losses.append(coord_loss)
        return features, xyzs, coord_losses

    @staticmethod
    def split_hierarchy_pack(geom_pack, indices, pts, raw_features=None):
        """Split batched backbone stage tensors and assignments by scene."""
        if pts is None or pts.ndim != 2:
            raise ValueError('geom_pts must have shape (depth, batch)')
        depth, batch_size = pts.shape
        counts = pts.long().cpu()
        raw_counts = counts[0].tolist()
        raw_total = sum(raw_counts)
        device = geom_pack['stage0_geo_feat_raw'].device

        global_assignments = []
        global_assignments.append(
            torch.arange(raw_total, device=device, dtype=torch.long))
        back_start = 2 * depth - 1
        for stage in range(1, depth):
            back_index = back_start + (depth - 1 - stage)
            if back_index >= len(indices):
                raise ValueError(
                    f'Missing raw-to-stage index {back_index} for stage{stage}')
            assignment = indices[back_index].to(device=device).long()
            if assignment.numel() != raw_total:
                raise ValueError(
                    'raw-to-stage assignment length must equal raw point '
                    f'count, got {assignment.numel()} and {raw_total}')
            global_assignments.append(assignment)

        stage_offsets = []
        for stage in range(depth):
            offsets = [0]
            for count in counts[stage].tolist():
                offsets.append(offsets[-1] + int(count))
            stage_offsets.append(offsets)

        scenes = []
        raw_offsets = stage_offsets[0]
        for scene_idx in range(batch_size):
            stages = []
            raw_start, raw_end = (
                raw_offsets[scene_idx], raw_offsets[scene_idx + 1])
            for stage in range(depth):
                feat_key = f'stage{stage}_geo_feat_raw'
                xyz_key = f'stage{stage}_xyz'
                if feat_key not in geom_pack or xyz_key not in geom_pack:
                    raise ValueError(f'Missing hierarchy tensors for stage{stage}')
                start = stage_offsets[stage][scene_idx]
                end = stage_offsets[stage][scene_idx + 1]
                assignment = global_assignments[stage][raw_start:raw_end]
                assignment = assignment - start
                stage_count = end - start
                if assignment.numel() and (
                        assignment.min().item() < 0 or
                        assignment.max().item() >= stage_count):
                    raise ValueError(
                        f'Invalid raw-to-stage assignment for stage{stage} '
                        f'in scene {scene_idx}')
                stage_data = dict(
                    features=geom_pack[feat_key][start:end],
                    xyz=geom_pack[xyz_key][start:end],
                    raw_to_stage=assignment)
                knn_key = f'stage{stage}_knn'
                if knn_key in geom_pack:
                    knn = geom_pack[knn_key][start:end].long() - start
                    if knn.numel() and (
                            knn.min().item() < 0 or
                            knn.max().item() >= stage_count):
                        raise ValueError(
                            f'Invalid local KNN for stage{stage} '
                            f'in scene {scene_idx}')
                    stage_data['knn'] = knn
                stages.append(stage_data)
            scene = dict(stages=stages)
            if raw_features is not None:
                scene['raw_features'] = raw_features[raw_start:raw_end]
            scenes.append(scene)
        return scenes

    def forward_batch(self, xyz, features, indices, pts,
                      return_hierarchy=False):
        encoder_indices = [idx.long() for idx in indices[::-1]]
        pts_list = pts.tolist()[::-1] if pts is not None else None
        if return_hierarchy:
            encoder_out = self._forward_encoder(
                xyz, features, encoder_indices, pts_list,
                return_geom_pack=True)
            point_features, coord_loss, geom_pack = encoder_out
            hierarchy = self.split_hierarchy_pack(
                geom_pack, indices, pts, raw_features=features)
        else:
            point_features, coord_loss = self._forward_encoder(
                xyz, features, encoder_indices, pts_list)
        if pts is None:
            result = ([point_features], [xyz], [coord_loss])
            if return_hierarchy:
                return (*result, hierarchy)
            return result

        counts = pts[0].tolist()
        point_features = list(torch.split(point_features, counts, dim=0))
        xyzs = list(torch.split(xyz, counts, dim=0))
        result = (point_features, xyzs, [coord_loss])
        if return_hierarchy:
            return (*result, hierarchy)
        return result
