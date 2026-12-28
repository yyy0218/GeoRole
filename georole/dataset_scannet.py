from pathlib import Path
import math
import pickle
import random

import numpy as np
import torch
from mmengine.registry import FUNCTIONS
from mmdet3d.registry import DATASETS
from mmdet3d.structures import Det3DDataSample, PointData

from .backbone_ops import _backbone_module
from .dataset_scannet_base import ScanNet200SegDataset_, ScanNetSegDataset_
from .structures import InstanceData_
from .transforms import AddSuperPointAnnotations


def _load_oneformer_infos(data_root, ann_file):
    ann_path = Path(ann_file)
    if not ann_path.is_absolute():
        ann_path = Path(data_root) / ann_file
    with ann_path.open('rb') as f:
        info = pickle.load(f)
    data_list = info['data_list'] if isinstance(info, dict) else info
    scenes = {}
    for item in data_list:
        lidar_path = item['lidar_points']['lidar_path']
        scene_name = Path(lidar_path).stem
        scenes[scene_name] = item
    return scenes


def _load_mask(path, dtype):
    return np.fromfile(path, dtype=dtype)


def _compact_superpoints(sp_pts_mask):
    return np.unique(sp_pts_mask, return_inverse=True)[1].astype(np.int64)


def _compact_instances(pts_instance_mask, pts_semantic_mask, num_classes,
                       stuff_classes):
    pts_instance_mask = pts_instance_mask.copy()
    pts_instance_mask[pts_semantic_mask == num_classes] = -1
    for stuff_cls in stuff_classes:
        pts_instance_mask[pts_semantic_mask == stuff_cls] = -1
    unique = np.unique(pts_instance_mask)
    start = -1 if unique[0] == -1 else 0
    mapping = {int(value): i + start for i, value in enumerate(unique)}
    return np.array([mapping[int(value)] for value in pts_instance_mask],
                    dtype=np.int64)


def _resolve_meta(meta):
    if 'scene_name' in meta:
        orig_idx = meta['orig_idx'].cpu().numpy()
        return [meta['scene_name']], np.zeros_like(orig_idx), orig_idx
    return (
        list(meta['scene_names']),
        meta['scene_ids'].cpu().numpy(),
        meta['orig_idx'].cpu().numpy())


def _load_dataset_symbols():
    """Import the dataset helpers of the external backbone package."""
    module = _backbone_module('datasets.scannet')
    return (module.ScanNetV2, module.get_mix_prob,
            module.grid_subsampling, module.grid_subsampling_test)


def build_scannet_dataset_class():
    """Build a ScanNetV2 subclass that preserves scene mixing with point meta."""
    (ScanNetV2, get_mix_prob, grid_subsampling,
     grid_subsampling_test) = _load_dataset_symbols()

    class ScanNetV2WithMixMeta(ScanNetV2):

        def __getitem__(self, idx):
            if not self.return_scene_meta or self.test:
                return super().__getitem__(idx)

            idx //= self.loop
            xyz, col, norm, lbl = self.datas[idx]
            # Some backbone versions expose only ``grid_size`` while others
            # add ``_select_grid_size`` for stochastic
            # hierarchy levels.  The mixed pretraining contract uses fixed
            # levels, so retain the exact grid sizes when the
            # optional selector is absent.
            if hasattr(self, '_select_grid_size'):
                grid_size = self._select_grid_size()
            else:
                grid_size = list(self.grid_size)
            scene_name = self.scene_names[idx]
            scene_names = [scene_name]
            scene_ids = torch.zeros(lbl.shape[0], dtype=torch.long)
            orig_idx = torch.arange(lbl.shape[0], dtype=torch.long)

            mix = bool(
                self.allow_mix and self.train
                and random.random() < get_mix_prob())
            if mix:
                mix_idx = random.randrange(0, len(self.datas))
                x2, c2, n2, l2 = self.datas[mix_idx]
                scene_names.append(self.scene_names[mix_idx])
                scene_ids2 = torch.ones(l2.shape[0], dtype=torch.long)
                orig_idx2 = torch.arange(l2.shape[0], dtype=torch.long)

            if self.train:
                angle = random.random() * 2 * math.pi
                cos, sin = math.cos(angle), math.sin(angle)
                rotmat = torch.tensor(
                    [[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
                norm = norm @ rotmat
                rotmat *= random.uniform(0.8, 1.2)
                xyz = xyz @ rotmat
                xyz = self.els(xyz)

                if mix:
                    angle = random.random() * 2 * math.pi
                    cos, sin = math.cos(angle), math.sin(angle)
                    rotmat = torch.tensor(
                        [[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]])
                    n2 = n2 @ rotmat
                    rotmat *= random.uniform(0.8, 1.2)
                    x2 = x2 @ rotmat
                    x2 = self.els(x2)

                    xyz[:, 2] -= xyz[:, 2].min()
                    x2[:, 2] -= x2[:, 2].min()
                    pick1 = random.choice(xyz)
                    pick2 = random.choice(x2)
                    x2[:, :2] += pick1[:2] - pick2[:2]

                    xyz = torch.cat([xyz, x2], dim=0)
                    norm = torch.cat([norm, n2], dim=0)
                    col = torch.cat([col, c2], dim=0)
                    lbl = torch.cat([lbl, l2], dim=0)
                    scene_ids = torch.cat([scene_ids, scene_ids2], dim=0)
                    orig_idx = torch.cat([orig_idx, orig_idx2], dim=0)

                xmin = xyz.min(dim=0)[0]
                xyz -= xmin
                if mix:
                    pick1 -= xmin
                else:
                    pick1 = random.choice(xyz)

            if self.train:
                indices = grid_subsampling(xyz, grid_size[0], 2.5 / 1.5)
            else:
                indices = grid_subsampling_test(
                    xyz, grid_size[0], 2.5 / 1.5, pick=0)

            xyz = xyz[indices]
            scene_ids = scene_ids[indices]
            orig_idx = orig_idx[indices]

            if not self.train:
                xyz -= xyz.min(dim=0)[0]

            if xyz.shape[0] > self.max_pts and self.train:
                pt = pick1
                condition = (xyz - pt).square().sum(dim=1).argsort()[
                    :self.max_pts].sort()[0]
                xyz = xyz[condition]
                indices = indices[condition]
                scene_ids = scene_ids[condition]
                orig_idx = orig_idx[condition]

            col = col[indices]
            lbl = lbl[indices]
            norm = norm[indices]
            col = col.float()

            if self.train and random.random() < 0.2:
                col.fill_(0.)
            else:
                if self.train and random.random() < 0.2:
                    colmin = col.min(dim=0, keepdim=True)[0]
                    colmax = col.max(dim=0, keepdim=True)[0]
                    scale = 255 / (colmax - colmin)
                    alpha = random.random()
                    col = (
                        (1 - alpha + alpha * scale) * col
                        - alpha * colmin * scale)
                col.mul_(1 / 250.)
            if self.zero_normals:
                norm.fill_(0.)
            elif self.train and random.random() < 0.2:
                norm.fill_(0.)

            height = xyz[:, 2:] * (1 / 2.6)
            feature = torch.cat([col, height, norm], dim=1)

            geom_indices = []
            self.knn(xyz, grid_size[::-1], self.k[::-1], geom_indices)

            xyz.mul_(60)
            meta = {
                "scene_names": scene_names,
                "scene_ids": scene_ids.contiguous(),
                "orig_idx": orig_idx.contiguous(),
                "grid_size": tuple(float(value) for value in grid_size),
                "coord_scale": 60.0,
            }
            return xyz, feature, geom_indices, lbl, meta

    return ScanNetV2WithMixMeta


def make_scannet_sample(geom_record,
                                  oneformer_scenes,
                                  seg_label_mapping,
                                  num_classes,
                                  stuff_classes,
                                  merge_non_stuff_cls=False,
                                  swap_chair_floor=False,
                                  test_mode=False):
    xyz, features, indices, _, meta = geom_record
    scene_names, scene_ids, orig_idx = _resolve_meta(meta)
    pts_semantic_mask = np.full(orig_idx.shape[0], num_classes, dtype=np.int64)
    raw_instance_mask = np.full(orig_idx.shape[0], -1, dtype=np.int64)
    raw_superpoint_mask = np.full(orig_idx.shape[0], -1, dtype=np.int64)
    superpoint_offset = 0
    instance_offset = 0
    for scene_id, scene_name in enumerate(scene_names):
        mask = scene_ids == scene_id
        if not mask.any():
            continue
        scene_orig_idx = orig_idx[mask]
        masks = oneformer_scenes[scene_name]
        if len(masks['superpoint']) == 0:
            continue
        pts_semantic_mask[mask] = seg_label_mapping[
            _swap_chair_floor(
                masks['semantic'][scene_orig_idx])
            if swap_chair_floor else masks['semantic'][scene_orig_idx]]
        scene_instances = masks['instance'][scene_orig_idx].copy()
        valid_instance = scene_instances >= 0
        if valid_instance.any():
            scene_instances[valid_instance] += instance_offset
            instance_offset = int(scene_instances[valid_instance].max()) + 1
        raw_instance_mask[mask] = scene_instances
        scene_superpoints = masks['superpoint'][scene_orig_idx].copy()
        if scene_superpoints.size == 0:
            continue
        scene_superpoints += superpoint_offset
        superpoint_offset = int(scene_superpoints.max()) + 1
        raw_superpoint_mask[mask] = scene_superpoints

    missing_superpoints = raw_superpoint_mask < 0
    if missing_superpoints.any():
        raw_superpoint_mask[missing_superpoints] = (
            np.arange(missing_superpoints.sum(), dtype=np.int64)
            + superpoint_offset)

    pts_instance_mask = _compact_instances(
        raw_instance_mask, pts_semantic_mask, num_classes, stuff_classes)
    sp_pts_mask = _compact_superpoints(raw_superpoint_mask)

    results = dict(
        pts_semantic_mask=pts_semantic_mask,
        pts_instance_mask=pts_instance_mask,
        sp_pts_mask=sp_pts_mask)
    if test_mode:
        results['eval_ann_info'] = dict(
            pts_semantic_mask=pts_semantic_mask.copy(),
            pts_instance_mask=pts_instance_mask.copy(),
            sp_pts_mask=sp_pts_mask.copy(),
            lidar_idx='+'.join(scene_names))

    annotator = AddSuperPointAnnotations(
        num_classes=num_classes,
        stuff_classes=stuff_classes,
        merge_non_stuff_cls=merge_non_stuff_cls)
    results = annotator.transform(results)

    gt_pts_seg = PointData(
        pts_semantic_mask=torch.as_tensor(
            results['pts_semantic_mask'], dtype=torch.long),
        pts_instance_mask=torch.as_tensor(
            results['pts_instance_mask'], dtype=torch.long),
        sp_pts_mask=torch.as_tensor(results['sp_pts_mask'], dtype=torch.long))
    gt_instances_3d = InstanceData_()
    gt_instances_3d.labels_3d = torch.as_tensor(
        results['gt_labels_3d'], dtype=torch.long)
    gt_instances_3d.sp_masks = torch.as_tensor(
        results['gt_sp_masks'], dtype=torch.bool)

    data_sample = Det3DDataSample()
    data_sample.gt_pts_seg = gt_pts_seg
    data_sample.gt_instances_3d = gt_instances_3d
    data_sample.gt_instances = InstanceData_()
    data_sample.set_metainfo(dict(
        scene_names=scene_names,
        scene_ids=torch.as_tensor(scene_ids, dtype=torch.long),
        orig_idx=torch.as_tensor(orig_idx, dtype=torch.long)))
    data_sample.eval_ann_info = results.get('eval_ann_info')

    inputs = dict(
        geom_xyz=xyz,
        geom_features=features,
        geom_indices=indices)

    return dict(inputs=inputs, data_samples=data_sample)


def _swap_chair_floor(mask):
    swapped = mask.copy()
    swapped[mask == 2] = 3
    swapped[mask == 3] = 2
    return swapped


@DATASETS.register_module()
class GeoRoleScanNetDataset:
    """ScanNet dataset that keeps the backbone preprocessing as the source of truth."""

    METAINFO = ScanNetSegDataset_.METAINFO

    def __init__(self,
                 split,
                 geom_data_root,
                 oneformer_data_root,
                 oneformer_ann_file,
                 ks=(24, 32, 32, 32, 32),
                 grid_sizes=(0.02, 0.04, 0.08, 0.16, 0.32),
                 max_pts=80000,
                 loop=6,
                 train=None,
                 test_mode=False,
                 allow_mix=False,
                 num_classes=20,
                 stuff_classes=(0, 1),
                 merge_non_stuff_cls=False,
                 swap_chair_floor=False,
                 paired_hierarchy=False,
                 zero_normals=False,
                 **kwargs):

        self.metainfo = dict(self.METAINFO)
        self.num_classes = num_classes
        self.stuff_classes = list(stuff_classes)
        self.merge_non_stuff_cls = merge_non_stuff_cls
        self.swap_chair_floor = bool(swap_chair_floor)
        self.paired_hierarchy = bool(paired_hierarchy)
        self.zero_normals = bool(zero_normals)
        self.test_mode = test_mode
        self.oneformer_data_root = Path(oneformer_data_root)
        self.oneformer_infos = _load_oneformer_infos(
            self.oneformer_data_root, oneformer_ann_file)
        self.oneformer_scenes = {}
        self.seg_label_mapping = self._build_seg_label_mapping()

        return_mm_feat = bool(kwargs.pop('return_mm_feat', False))
        mm_min_view_count = int(kwargs.pop('mm_min_view_count', 1))

        ScanNetV2WithMixMeta = build_scannet_dataset_class()
        self.geom_dataset = ScanNetV2WithMixMeta(
            split=split,
            data_root=geom_data_root,
            ks=list(ks),
            grid_sizes=list(grid_sizes),
            max_pts=max_pts,
            loop=loop,
            train=train,
            test=False,
            return_scene_meta=True,
            allow_mix=allow_mix,
            **kwargs)
        self.geom_dataset.return_mm_feat = return_mm_feat
        self.geom_dataset.mm_min_view_count = mm_min_view_count
        self.geom_dataset.zero_normals = self.zero_normals
        self.raw_xyz_by_scene = None

    def _build_seg_label_mapping(self):
        seg_max_cat_id = len(self.METAINFO['seg_all_class_ids'])
        mapping = np.ones(seg_max_cat_id + 1, dtype=np.int64) * self.num_classes
        for cls_idx, cat_id in enumerate(self.METAINFO['seg_valid_class_ids']):
            mapping[cat_id] = cls_idx
        return mapping

    def _load_oneformer_scene(self, scene_name):
        cached = self.oneformer_scenes.get(scene_name)
        if cached is not None:
            return cached
        info = self.oneformer_infos[scene_name]
        semantic_path = self.oneformer_data_root / 'semantic_mask' / \
            info['pts_semantic_mask_path']
        instance_path = self.oneformer_data_root / 'instance_mask' / \
            info['pts_instance_mask_path']
        superpoint_path = self.oneformer_data_root / 'super_points' / \
            info['super_pts_path']
        scene = dict(
            semantic=_load_mask(semantic_path, np.int64),
            instance=_load_mask(instance_path, np.int64),
            superpoint=_load_mask(superpoint_path, np.int64))
        self.oneformer_scenes[scene_name] = scene
        return scene

    def __len__(self):
        return len(self.geom_dataset)

    def __getitem__(self, idx):
        geom_record = self.geom_dataset[idx]
        meta = geom_record[-1]
        scene_names = [meta['scene_name']] if 'scene_name' in meta else \
            list(meta['scene_names'])
        oneformer_scenes = {
            scene_name: self._load_oneformer_scene(scene_name)
            for scene_name in scene_names
        }
        sample = make_scannet_sample(
            geom_record,
            oneformer_scenes,
            self.seg_label_mapping,
            num_classes=self.num_classes,
            stuff_classes=self.stuff_classes,
            merge_non_stuff_cls=self.merge_non_stuff_cls,
            swap_chair_floor=self.swap_chair_floor,
            test_mode=self.test_mode)
        if self.paired_hierarchy:
            if not self.geom_dataset.train:
                raise ValueError(
                    'paired_hierarchy is a training-only tokenization view')
            coord_scale = float(meta.get('coord_scale', 60.0))
            hierarchy_xyz = geom_record[0].detach().float().div(coord_scale)
            grid_size = list(meta.get(
                'grid_size', self.geom_dataset.grid_size))
            alt_indices = []
            self.geom_dataset.knn(
                hierarchy_xyz,
                grid_size[::-1],
                self.geom_dataset.k[::-1],
                alt_indices)
            sample['inputs']['geom_alt_indices'] = alt_indices
        return sample


@DATASETS.register_module()
class GeoRoleScanNet200Dataset(GeoRoleScanNetDataset):
    """ScanNet200 variant of the ScanNet dataset bridge."""

    METAINFO = ScanNet200SegDataset_.METAINFO


@FUNCTIONS.register_module()
def georole_collate(data_batch):
    fix_indices = _backbone_module('datasets.scannet').fix_indices

    xyz = [item['inputs']['geom_xyz'] for item in data_batch]
    features = [item['inputs']['geom_features'] for item in data_batch]
    rgb_images = [
        item['inputs'].get('geom_rgb_images') for item in data_batch]
    rgb_patch_indices = [
        item['inputs'].get('geom_rgb_patch_indices') for item in data_batch]
    rgb_raw_images = [
        item['inputs'].get('geom_rgb_raw_images') for item in data_batch]
    rgb_point_uv = [
        item['inputs'].get('geom_rgb_point_uv') for item in data_batch]
    rgb_proposals = [
        item['inputs'].get('geom_rgb_proposals') for item in data_batch]
    def collate_hierarchy(key):
        all_indices = [
            [idx.clone() for idx in item['inputs'][key]]
            for item in data_batch]
        depth = (len(all_indices[0]) + 2) // 3
        cnt1 = [0] * depth
        pts = []
        fixed_indices = []
        for indices in all_indices:
            pts.extend(x.shape[0] for x in indices[:2 * depth:2])
            cnt2 = []
            fix_indices(indices[::-1], cnt1[::-1], cnt2)
            cnt1 = cnt2
            fixed_indices.append(indices)
        return (
            [torch.cat(ids, dim=0) for ids in zip(*fixed_indices)],
            torch.tensor(pts, dtype=torch.int64).view(
                -1, depth).transpose(0, 1).contiguous())

    fixed_indices, pts = collate_hierarchy('geom_indices')

    inputs = dict(
        geom_xyz=torch.cat(xyz, dim=0),
        geom_features=torch.cat(features, dim=0),
        geom_indices=fixed_indices,
        geom_pts=pts)
    full_nns = [
        item['inputs'].get('geom_full_nn') for item in data_batch]
    if any(full_nn is not None for full_nn in full_nns):
        if not all(full_nn is not None for full_nn in full_nns):
            raise ValueError(
                'All batch items must provide geom_full_nn when any item does')
        inputs['geom_full_nn'] = full_nns
    teacher_points = [
        item['inputs'].get('teacher_points') for item in data_batch]
    if any(points is not None for points in teacher_points):
        if not all(points is not None for points in teacher_points):
            raise ValueError(
                'All batch items must provide teacher_points when any item '
                'provides them')
        inputs['teacher_points'] = teacher_points
    teacher_regions = [
        item['inputs'].get('teacher_regions') for item in data_batch]
    if any(regions is not None for regions in teacher_regions):
        if not all(regions is not None for regions in teacher_regions):
            raise ValueError(
                'All batch items must provide teacher_regions when any item '
                'does')
        inputs['teacher_regions'] = teacher_regions
    alt_indices = [
        item['inputs'].get('geom_alt_indices') for item in data_batch]
    if any(indices is not None for indices in alt_indices):
        if not all(indices is not None for indices in alt_indices):
            raise ValueError(
                'All batch items must provide geom_alt_indices when any item '
                'provides a paired hierarchy')
        fixed_alt_indices, alt_pts = collate_hierarchy('geom_alt_indices')
        inputs['geom_alt_indices'] = fixed_alt_indices
        inputs['geom_alt_pts'] = alt_pts
    if any(images is not None for images in rgb_images):
        if not all(images is not None for images in rgb_images):
            raise ValueError(
                'All batch items must provide geom_rgb_images when any item '
                'provides online RGB-D inputs')
        inputs['geom_rgb_images'] = rgb_images
        inputs['geom_rgb_patch_indices'] = rgb_patch_indices
    if any(images is not None for images in rgb_raw_images):
        if not all(images is not None for images in rgb_raw_images):
            raise ValueError(
                'All batch items must provide geom_rgb_raw_images when any '
                'item provides object-crop RGB inputs')
        inputs['geom_rgb_raw_images'] = rgb_raw_images
        inputs['geom_rgb_point_uv'] = rgb_point_uv
    if any(proposals is not None for proposals in rgb_proposals):
        if not all(proposals is not None for proposals in rgb_proposals):
            raise ValueError(
                'All batch items must provide geom_rgb_proposals when any '
                'item provides detector proposals')
        inputs['geom_rgb_proposals'] = rgb_proposals

    return dict(
        inputs=inputs,
        data_samples=[item['data_samples'] for item in data_batch])
