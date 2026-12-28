# Data

The film of the office and the film of the castle are not stored here.

## The office
TUM RGB-D dataset, sequence `freiburg3_long_office_household`, Technical University of Munich, CC BY 4.0. Page: https://cvg.cit.tum.de/data/datasets/rgbd-dataset

1. Download `rgbd_dataset_freiburg3_long_office_household.tgz` from that page and unpack it.
2. Copy the content of the folder into `office/`, so that you have `office/rgb/`, `office/depth/` and `office/groundtruth.txt`.

We use all 2585 colour pictures, and about every fifth depth picture. The depth is only used by `direct.py` and `maps.py`. The way of the camera was measured with cameras in the room.

## The castle
Katz Castle in Germany, filmed by a drone. Film: MARROS on Pexels, https://www.pexels.com/video/drone-footage-of-a-medieval-castle-11187237/ (Pexels License: free to use). Save it as `castle.mp4`.

## Results
| File | What it is |
|---|---|
| `trajectory.png` | our way and the truth, made by `plot_way.py` |
| `results/slam.npz` | the way after every step, the keyframes and the points, made by `slam.py` |
| `results/castle_colmap.npz` | 106 places of the drone from COLMAP (part 29), to compare with |
| `results/fusion.npz`, `results/relocalise.npz`, `results/drone.npz` | made by the scripts with the same names |
