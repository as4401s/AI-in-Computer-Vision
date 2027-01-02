"""live.py : the hall goes on living. A fixed camera looks at the table, and everything that isn't in the map yet is added to it.

What it needs:   the map of map3d.py, and one new photo of the same table. The camera finds out where it is with the markers.
What to expect:  about 15 seconds with the two networks of watch.py on a small computer

  python live.py ../data/table1 ../data/later.jpg
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from answer import CUBE, Map, use
from map3d import MARKER_SIZE, MARKERS


def where_am_i(photo, focal=None):
    """The camera sees the markers, and we know where they are. So it can calculate its own place (PnP, from part 29)."""
    grey, s = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY), MARKER_SIZE / 2
    quads, names, _ = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)).detectMarkers(grey)
    here, there = [], []
    for quad, name in zip(quads, names.ravel()):
        if int(name) in MARKERS:
            x, y = MARKERS[int(name)]
            here += list(quad[0] + .5)
            there += [(x - s, y - s, 0), (x - s, y + s, 0), (x + s, y + s, 0), (x + s, y - s, 0)]
    here, there, best = np.array(here, np.float64), np.array(there, np.float64), None
    for f in [focal] if focal else np.arange(.6, 2., .005) * photo.shape[1]:    # we don't know the lens? try some
        K = np.array([[f, 0, photo.shape[1] / 2], [0, f, photo.shape[0] / 2], [0, 0, 1.]])
        ok, turn, step = cv2.solvePnP(there, here, K, None, flags=cv2.SOLVEPNP_SQPNP)
        turn, step = cv2.solvePnPRefineLM(there, here, K, None, turn, step)
        miss = np.linalg.norm(cv2.projectPoints(there, turn, step, K, None)[0][:, 0] - here, axis=1).mean()
        if best is None or miss < best[0]:
            best = (miss, K, cv2.Rodrigues(turn)[0], step.ravel())
    return best


def on_the_table(u, v, K, R, t, x=None):
    """The place on the table that this pixel looks at. With x: the height at which the ray passes over this x."""
    ray, eye = R.T @ np.linalg.solve(K, [u, v, 1]), -R.T @ t
    k = -eye[2] / ray[2] if x is None else (x - eye[0]) / ray[0]
    return eye + k * ray


def news(world, found, cuts, K, R, t, words, tell=print):
    """Which outlines belong to nothing in the map?"""
    h, w = cuts.shape[1:]
    known = []
    for thing in world.things:
        p = thing["points"] @ R.T + t
        uv = (p[:, :2] / p[:, 2:] * K[0, 0] + K[:2, 2]).round().astype(int)
        mask = np.zeros((h, w), np.uint8)
        ok = ((uv >= 0) & (uv < [w, h])).all(1)
        mask[uv[ok, 1], uv[ok, 0]] = 1
        known.append(cv2.dilate(mask, np.ones((15, 15), np.uint8)) > 0)
    out = []
    for row, cut in zip(found, cuts):
        v, u = np.nonzero(cut)
        if len(v) < 150 or row[1] < .25 or words[int(row[0])] in ("robot arm", "cardboard box"):
            continue
        foot = on_the_table(np.median(u[v > np.percentile(v, 97)]), v.max(), K, R, t)
        ray = R.T @ np.linalg.solve(K, [np.median(u), np.median(v), 1])
        steep = -ray[2] / np.linalg.norm(ray) > .8                               # from above, we see the place, but not the height
        if steep:
            foot = on_the_table(np.median(u), np.median(v), K, R, t)
        if not (-.28 < foot[0] < .95 and -.8 < foot[1] < .8) or max((k & cut).sum() for k in known) > .4 * cut.sum():
            continue
        width = np.ptp(np.percentile(u[v > np.percentile(v, 80)], [2, 98])) / K[0, 0] * np.linalg.norm(foot + R.T @ t)
        top = .1
        if not steep:
            foot[0] -= width / 2                                                 # the foot that we see is the front of it
            top = on_the_table(np.median(u[v < np.percentile(v, 3)]), v.min(), K, R, t, foot[0])[2]
        size = np.array([width, width, top])
        points = np.stack(np.meshgrid(*[np.arange(-s / 2, s / 2, CUBE) if k < 2 else np.arange(0, s, CUBE) for k, s in enumerate(size)], indexing="ij"), -1).reshape(-1, 3) + [*foot[:2], 0]
        points = np.unique(np.round((points - world.corner) / CUBE - .5), axis=0) * CUBE + CUBE / 2 + world.corner      # only whole cubes
        out.append(dict(name=words[int(row[0])], middle=[*foot[:2], top / 2], low=points.min(0), high=points.max(0), photos=1, points=points, tree=cKDTree(points)))
        tell(f"new: {out[-1]['name']} at x {foot[0] * 100:.0f} cm, y {foot[1] * 100:.0f} cm, {width * 100:.0f} cm wide" + ("" if steep else f" and {top * 100:.0f} cm tall"))
    return out


def add(world, new):
    """New things go into the list, and their cubes are full from now on."""
    for t in new:
        world.things.append(t)
        at = np.floor((t["points"] - world.corner) / CUBE).astype(int)
        world.state[tuple(at[((at >= 0) & (at < world.state.shape)).all(1)].T)] = 2


if __name__ == "__main__":
    from PIL import Image
    from watch import WORDS, Watcher
    world, photo, start = Map(sys.argv[1]), np.array(Image.open(sys.argv[2]).convert("RGB")), time.time()
    miss, K, R, t = where_am_i(photo)
    print(f"the camera is at {np.round(-R.T @ t, 2)}, the markers fit to {miss:.1f} pixels")
    store = Path(sys.argv[2]).with_suffix(".seen.npz")
    if store.exists():
        z = np.load(store)
        found, cuts = z["found"], np.unpackbits(z["cut"], axis=-1)[..., :photo.shape[1]] > 0
    else:
        watcher = Watcher()
        found = watcher.find(Image.fromarray(photo))
        cuts = watcher.cut(Image.fromarray(photo), [f[2:] for f in found])
    new = news(world, found, cuts, K, R, t, WORDS)
    question = "Can the arm carry the small box to the crate at a height of 25 cm?"
    print(question)
    print("before:", use(world, "carry", question))
    add(world, new)
    print("now:   ", use(world, "carry", question))
