"""Turn a depth map into a cloud of points in space.

What it does : reads a real photo of a desk and its depth map, calculates X, Y and Z for every pixel, and
               writes the coloured points into a file that every 3D viewer can open
What it needs: numpy and opencv-python
What to expect: 248,250 points with three numbers each, and the file desk.ply
Run          : python code/depth_to_cloud.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"

# --- 1. The two pictures ----------------------------------------------------------------------------
color = cv2.imread(str(DATA / "desk_color.png"))[:, :, ::-1]          # OpenCV gives blue, green, red
depth = cv2.imread(str(DATA / "desk_depth.png"), cv2.IMREAD_UNCHANGED) / 5000   # 5000 means one metre
f, cx, cy = 525.0, 319.5, 239.5            # the camera: focal length and middle, in pixels

# --- 2. The formula from video 2, for all pixels at once -----------------------------------------------
v, u = np.indices(depth.shape)             # the number of the row and the column of every pixel
X = (u - cx) * depth / f
Y = (v - cy) * depth / f
points = np.stack([X, Y, depth], axis=-1)

# --- 3. Keep only the pixels that got an answer ----------------------------------------------------------
good = depth > 0
points, color = points[good], color[good]
print(points.shape)
print(f"no answer: {100 * (1 - good.mean()):.1f} % of the pixels")
print("nearest point:", round(float(points[:, 2].min()), 2), "m, farthest:", round(float(points[:, 2].max()), 2), "m")

# --- 4. Save them. Open the file for example with MeshLab or CloudCompare (both are free) ------------------
table = np.empty(len(points), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
table["p"], table["c"] = points, color
header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
          "property float x\nproperty float y\nproperty float z\n"
          "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
(DATA / "desk.ply").write_bytes(header.encode() + table.tobytes())
print("saved data/desk.ply")
