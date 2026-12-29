# Data

## The five photos (`photos/`)
DIODE data set (Dense Indoor and Outdoor DEpth), MIT License, page: https://diode-dataset.org

| File | Photo in the validation set |
|---|---|
| `desk` | `indoors/scene_00020/scan_00187/00020_00187_indoors_270_000` |
| `hall` | `indoors/scene_00019/scan_00183/00019_00183_indoors_230_010` |
| `plant` | `indoors/scene_00020/scan_00185/00020_00185_indoors_330_010` |
| `picture` | `indoors/scene_00020/scan_00185/00020_00185_indoors_300_030` |
| `lamp` | `indoors/scene_00020/scan_00185/00020_00185_indoors_160_010` |

`*_laser.png` is the depth of the laser scanner in millimetres. 0 means that the laser got no answer. We saved the photos as JPG and rounded the depth to millimetres.

The licence text is in `photos/LICENSE-DIODE.txt`. If you share the photos, keep this file.

## The desk film (only for `many_views.py`)
TUM RGB-D dataset, sequence `freiburg2_desk`, Technical University of Munich, CC BY 4.0. Page: https://cvg.cit.tum.de/data/datasets/rgbd-dataset

It is not stored here. Prepare it as in part 29: `desk/groundtruth.txt`, every fifteenth photo in `desk/rgb/`, and the depth pictures in `desk/depth/`.

## Depth Anything 3 (only for `many_views.py`)
1. The code, Apache 2.0: `git clone https://github.com/ByteDance-Seed/depth-anything-3` into this folder.
2. The numbers of the small model, Apache 2.0: `model.safetensors` from https://huggingface.co/depth-anything/DA3-SMALL into the folder `da3-small`.
