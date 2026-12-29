"""lidar_bev.py : the points of a spinning laser become a map from above. NumPy only.

What it needs:   numpy, pillow, and the file data/street.npz of this folder
What to expect:  data/out/laser_map.png, in less than a second
"""
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"


def bird_view(points, cell=.5, half=50.):
    """Every point falls into one cell. The cell keeps the height of its highest point."""
    n = int(2 * half / cell)
    i = np.floor((points[:, 0] + half) / cell).astype(int)  # the column
    j = np.floor((points[:, 1] + half) / cell).astype(int)  # the row
    ok = (i >= 0) & (i < n) & (j >= 0) & (j < n)  # only what is on the map
    grid = np.full((n, n), -9.)
    np.maximum.at(grid, (j[ok], i[ok]), points[ok, 2])      # the highest wins
    return grid


if __name__ == "__main__":
    street = np.load(DATA / "street.npz")
    points = street["points"][street["spinning"]] / 100         # stored in centimetres
    points[:, 2] -= street["ground"]                            # height above the road
    print(f"{len(points):,} points in one turn of the laser")
    for cell in (.5, .1):
        grid = bird_view(points, cell)
        full = grid > -9
        print(f"cells of {cell} m: {grid.shape[0]} x {grid.shape[1]} = {grid.size:,}, with a point: {full.sum():,} ({full.mean():.1%})")
    boxes = np.unique(np.floor((points[(np.abs(points[:, :2]) < 50).all(1) & (points[:, 2] > -1) & (points[:, 2] < 4)] + [50, 50, 1]) / .1).astype(int), axis=0)
    print(f"voxels of 0.1 m: 1000 x 1000 x 50 = {1000 * 1000 * 50:,}, with a point: {len(boxes):,} ({len(boxes) / 5e7:.2%})")
    grid = bird_view(points, .1)
    (DATA / "out").mkdir(exist_ok=True)
    Image.fromarray((np.clip((grid + .3) / 4, 0, 1) * 255).astype(np.uint8)[::-1]).save(DATA / "out" / "laser_map.png")
