"""prepare_points.py : single moments of many streets, as points with a class, for point_labels.py.

What it needs:   numpy, pandas, and the internet (it reads about 1 GB of PandaSet and writes about 60 MB)
What to expect:  about 10 minutes
"""
import sys

import numpy as np

from lift_splat import DATA
from occupancy import GROUP_OF
from pandaset import Street
from prepare import STREETS

if __name__ == "__main__":
    folder = DATA / "points"
    folder.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    for name in sys.argv[1:] or STREETS:
        if all((folder / f"{name}_{t:02d}.npz").exists() for t in (10, 30, 50, 70)):
            continue                                                                   # already there
        street = Street(name)
        for t in (10, 30, 50, 70):
            path = folder / f"{name}_{t:02d}.npz"
            if path.exists():
                continue
            p, light, _, c = street.points(t, labels=True)
            far = np.hypot(p[:, 0], p[:, 1])
            kind = GROUP_OF[c]
            p = p - [0, 0, np.percentile(p[far < 15][:, 2], 8)]                    # height above the road
            ok = np.flatnonzero((far > 2.8) & (far < 40) & (kind != 255))
            ok = rng.permutation(ok)[:30000]
            np.savez_compressed(path, points=np.round(p[ok] * 100).astype(np.int16), light=np.clip(light[ok], 0, 255).astype(np.uint8), kind=kind[ok])
        print(name, "ready", flush=True)
