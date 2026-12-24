"""From the picture of a laser scanner to a street that you can walk through.

What it does : reads one full turn of a real LiDAR (128 beams, 1,024 directions) as a range image, and
               calculates x, y and z for every measurement with three formulas
What it needs: numpy and opencv-python
What to expect: 107,532 points, 18 % of the pixels without an answer (mostly the sky), the road about
               two metres below the sensor, and the files street.ply and street_from_above.png
Run          : python code/lidar_street.py
Note         : the small distance between the beams and the middle of the sensor is left out here, to keep
               the formulas short.
"""
import json
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def read_street():
    """Return the distances in metres, the points, and the reflectivity of one turn."""
    r = cv2.imread(str(DATA / "street_range_mm.png"), cv2.IMREAD_UNCHANGED) / 1000
    light = cv2.imread(str(DATA / "street_reflectivity.png"), cv2.IMREAD_UNCHANGED)
    angles = json.loads((DATA / "street_sensor.json").read_text())["elevation_degrees"]
    rows, cols = r.shape
    elevation = np.radians(angles)[:, None]                          # one angle for each beam
    azimuth = 2 * np.pi * (1 - np.arange(cols) / cols)[None, :]      # the full circle, one step per column
    x = r * np.cos(elevation) * np.cos(azimuth)
    y = r * np.cos(elevation) * np.sin(azimuth)
    z = r * np.sin(elevation)
    return r, np.stack(np.broadcast_arrays(x, y, z), axis=-1), light


if __name__ == "__main__":
    r, xyz, light = read_street()
    good = r > 0.5
    points = xyz[good]
    print(points.shape)
    print(f"no answer: {100 * (r == 0).mean():.1f} % of the pixels")
    near = points[np.hypot(points[:, 0], points[:, 1]) < 12]
    print("height of the road:", round(float(np.median(near[near[:, 2] < -1.2][:, 2])), 2), "m")

    # a picture from above: 15 pixels are one metre
    view = np.zeros((900, 900), np.uint8)
    col = (450 + points[:, 0] * 15).astype(int)
    row = (450 - points[:, 1] * 15).astype(int)
    inside = (col >= 0) & (col < 900) & (row >= 0) & (row < 900) & (points[:, 2] < 3)
    view[row[inside], col[inside]] = np.clip((points[inside, 2] + 2.5) * 60, 40, 255)
    cv2.imwrite(str(DATA / "street_from_above.png"), cv2.applyColorMap(view, cv2.COLORMAP_TURBO))

    table = np.empty(len(points), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    table["p"], table["c"] = points, np.clip(light[good][:, None] * 2.5, 20, 255)
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    (DATA / "street.ply").write_bytes(header.encode() + table.tobytes())
    print("saved data/street.ply and data/street_from_above.png")
