"""Turns the messages of a real event camera into a voxel grid, the form that a neural network can read.

What it does: takes 50 thousandths of a second of a real street at night, and sorts the events into five boxes.
What it needs: numpy, opencv-python. Input: data/night_street.npz (0.2 seconds of the eTraM recordings).
What to expect: a grid of 5 x 720 x 1280, and the picture data/voxel_boxes.png.
"""
from pathlib import Path
import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
d = np.load(DATA / "night_street.npz")
part = d["t"] < 50_000                                            # the time is in millionths of a second
t, x, y, p = (d[k][part].astype(int) for k in "txyp")
print(len(t), "events, the first four:", [(int(x[i]), int(y[i]), int(t[i]), int(p[i])) for i in range(4)])

def voxel_grid(t, x, y, p, B, H, W):
    grid = np.zeros((B, H, W))
    s = (B - 1) * (t - t[0]) / (t[-1] - t[0])      # place of the event
    box = np.floor(s).astype(int)
    sign = 2 * p - 1
    np.add.at(grid, (box, y, x), sign * (1 - s + box))
    np.add.at(grid, (np.minimum(box + 1, B - 1), y, x), sign * (s - box))
    return grid

grid = voxel_grid(t, x, y, p, 5, 720, 1280)
print(grid.shape)
print("sum of the grid:", round(grid.sum()), " sum of the signs:", (2 * p - 1).sum())

row = []
for box in grid[:, 60:260, 660:940]:                               # the car, once for every box
    picture = np.full((*box.shape, 3), 30, np.uint8)
    picture[box > 0.2], picture[box < -0.2] = (190, 245, 255), (255, 140, 50)
    row.append(picture)
cv2.imwrite(str(DATA / "voxel_boxes.png"), np.hstack(row))
