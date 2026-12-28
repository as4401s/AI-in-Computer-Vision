# Data

The photos and the film are not stored here.

## The desk
TUM RGB-D dataset, sequence `freiburg2_desk`, Technical University of Munich, CC BY 4.0. Page: https://cvg.cit.tum.de/data/datasets/rgbd-dataset

1. Download `rgbd_dataset_freiburg2_desk.tgz` from that page and unpack it.
2. Copy `groundtruth.txt` into `desk/`.
3. Copy every fifteenth photo (about two per second) from the folder `rgb` into `desk/rgb/`, and the depth pictures from the folder `depth` into `desk/depth/`. We used 206 photos. For 153 of them, the truth is known.

With other photos, the numbers are a little different.

## The castle
Katz Castle in Germany, filmed by a drone. Film: MARROS on Pexels, https://www.pexels.com/video/drone-footage-of-a-medieval-castle-11187237/ (Pexels License: free to use). `code/photos.py` fetches it.

## Results
| File | What it is |
|---|---|
| `results/two_photos.npz` | the pairs of photos 10 and 15, the fundamental matrix, the points in 3D, made by `epipolar.py` |
| `results/matching.npz`, `results/room.npz` | the pairs of SIFT and LightGlue, and 817 points in 3D, made by `matching.py` |
| `results/adjust.npz` | every step of the bundle adjustment, made by `adjust.py` |
