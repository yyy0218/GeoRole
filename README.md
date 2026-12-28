# GeoRole

Official implementation of **"GeoRole: Role-Specific Fusion of Geometric Evidence
for Unified 3D Segmentation."**

## Overview

GeoRole performs semantic, instance and panoptic segmentation of 3D indoor scenes
with a single set of queries. A hierarchical point backbone produces multi-scale
point features, which are pooled onto superpoints. On top of this representation
GeoRole introduces two components that assign geometric evidence to the role it is
best suited for:

- **Hierarchical Mask Formation (HMask).** Coarse and fine backbone stages carry
  complementary information. HMask aligns both to the superpoint domain, fuses
  them with a learned gate, and projects the result into the mask-feature space
  used for mask prediction.
- **Mask Relation Reasoning (MaskRelation).** Pairwise overlap and containment
  between soft masks are encoded into a relation descriptor, which biases query
  self-attention so that queries resolve their spatial relations during iterative
  decoding.

## Release status

This repository contains the GeoRole model, its ScanNet200 configuration and the
training and evaluation entry points. **The configurations for the remaining
datasets, the hierarchical backbone package and the trained weights will be
released in full once the paper is published.**

## Layout

```
georole/                    model, datasets, criteria and metrics
configs/
  georole_scannet200.py     self-contained ScanNet200 configuration
tools/
  train.py, test.py         training and evaluation entry points
  create_data.py            dataset preparation
  indoor_converter.py       info file creation
  scannet_data_utils.py     per-scene annotation loading
  update_infos_to_v2.py     annotation format conversion
```

## Requirements

- Python 3.10, PyTorch 2.x with CUDA
- MMEngine, MMCV, MMDetection3D, torch-scatter
- The hierarchical backbone package, which is maintained separately and released
  together with the full code. Once available, point the two environment
  variables below at it:

```bash
export GEOROLE_BACKBONE_ROOT=/path/to/backbone
export GEOROLE_BACKBONE_PACKAGE=backbone3d
```

Install the package itself in editable mode:

```bash
pip install -e .
```

## Data

ScanNet200 follows the standard preparation used by MMDetection3D, which yields
`data/scannet200` with the `scannet200_oneformer3d_infos_{train,val}.pkl`
annotation files. The backbone additionally reads per-scene point clouds and
coordinate statistics from `data/scannet200_hierarchy`. Adjust both paths at the
top of the configuration if your layout differs.

## Training

```bash
python tools/train.py configs/georole_scannet200.py
```

## Evaluation

```bash
python tools/test.py configs/georole_scannet200.py <checkpoint>
```

## License

See `LICENSE`.
