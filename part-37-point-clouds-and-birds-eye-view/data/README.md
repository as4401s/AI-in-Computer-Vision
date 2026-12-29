# Data

- `street.npz` and `photos/`: one moment of street 043 of **PandaSet** by Hesai and Scale AI, CC BY 4.0, https://pandaset.org . The points are in centimetres, seen from the car (right, front, up), with the brightness, the class and the cameras. The photos are smaller than the originals, and number plates and faces are blurred.
- `prepare.py`, `prepare_points.py` and `occupancy.py` read more streets of the same data set from https://huggingface.co/datasets/georghess/pandaset , only the parts that they need.
- Everything that the scripts make goes into `samples/`, `points/` and `out/`.

The papers use nuScenes and KITTI. Those data sets are only for research, so we do not use them here.
