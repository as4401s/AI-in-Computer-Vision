"""occupancy.py : 80 turns of the laser become a street of voxels, and every voxel knows what it is.

What it needs:   numpy, pandas, and the internet (it reads one street of PandaSet, about 250 MB)
What to expect:  a few minutes, and the file data/out/occupancy.npz

  python occupancy.py 043 0.4
"""
import sys

import numpy as np

from lift_splat import DATA
from pandaset import Street

GROUPS = {"road": [6, 7, 8, 9, 10, 12], "sidewalk": [11], "plants": [5], "building": [41], "vehicle": [13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23],
          "person": [24, 25, 26, 30, 31], "other": [34, 35, 36, 37, 38, 39, 40, 42]}
NAMES = list(GROUPS)
GROUP_OF = np.full(256, 255, np.uint8)
for number, classes in enumerate(GROUPS.values()):
    GROUP_OF[classes] = number


def occupancy(points, groups, voxel):
    """Every point falls into one voxel. The most frequent class in the voxel wins."""
    place = np.floor(points / voxel).astype(np.int64)
    voxels, index = np.unique(place, axis=0, return_inverse=True)
    votes = np.zeros((len(voxels), len(NAMES)), np.int32)
    np.add.at(votes, (index.ravel(), groups), 1)
    keep = votes.sum(1) >= 2                                            # one single point can be a mistake
    return voxels[keep], votes[keep].argmax(1)


if __name__ == "__main__":
    name, voxel = (sys.argv[1:] + ["043", "0.4"][len(sys.argv) - 1:])[:2]
    street, voxel = Street(name), float(voxel)
    points, groups = [], []
    for t in range(0, 80):
        p, _, _, c = street.points(t, labels=True)
        g = GROUP_OF[c]
        g[np.hypot(p[:, 0], p[:, 1]) < 2.8] = 255                       # our own car
        ok = (g != 255) & (np.abs(p[:, :2]) < 60).all(1)
        m = street.car(t)
        points.append((p[ok] @ m[:3, :3].T + m[:3, 3]).astype(np.float32)), groups.append(g[ok])       # one common street
    points, groups = np.concatenate(points), np.concatenate(groups)
    voxels, kind = occupancy(points, groups, voxel)
    size = np.ptp(voxels, axis=0) + 1
    print(f"{len(points):,} points from 80 turns of the laser")
    print(f"a room of {size[0]} x {size[1]} x {size[2]} voxels of {voxel} m, {len(voxels):,} of {np.prod(size):,} are not empty ({len(voxels) / np.prod(size):.1%})")
    print({n: int((kind == i).sum()) for i, n in enumerate(NAMES)})
    np.savez_compressed(DATA / "out" / "occupancy.npz", voxels=voxels.astype(np.int16), kind=kind.astype(np.uint8), voxel=voxel)
