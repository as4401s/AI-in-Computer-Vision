# Data

| File | What it shows | Where it comes from | Licence |
|---|---|---|---|
| `desk/` | a desk with many things, filmed by a camera with a depth sensor that walks around it | TUM RGB-D dataset, sequence freiburg2_desk, Technical University of Munich, https://cvg.cit.tum.de/data/datasets/rgbd-dataset, not stored here | CC BY 4.0 |
| the drone film | a road with a white car, from above | see `../../part-25-multi-object-tracking-bytetrack-botsort/data/README.md` | Pexels License |
| the robot films | a robot that stacks blocks, with 30 points and their true places in the picture | see `../../part-26-dense-2d-point-tracking-and-optical-flow/data/README.md` | CC BY 4.0 |
| `results/desk.npz` | the points on the desk, and their depths | made by `real_desk.py` | same as this repository |
| `results/robot3d.npz` | the points of the blocks in 3D | made by `robot_blocks.py` | same as this repository |
| `results/drone_map.npz` | the way from every picture to the map, and the way of the car | made by `drone_map.py` | same as this repository |
| `results/map.jpg` | all pictures of the drone on one map | made by `drone_map.py`, not stored here because it shows the film | Pexels License |

## The desk film
1. Download `rgbd_dataset_freiburg2_desk.tgz` from the page of the dataset (about 2 GB).
2. Unpack it, and rename the folder to `desk`. Inside of it are `rgb`, `depth` and `groundtruth.txt`.
