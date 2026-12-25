"""Click once on the handle of a mug, and find the same place from another side. How exact is it, in centimetres and in pixels?

What it does : 1. one click on the handle in one photo, then the best match in other photos of the same desk
               2. a real test: the depth camera and the known place of the camera tell us where every point must be in the other photo.
                  We compare this with the match of the network, for small and for large changes of the viewing direction
               3. a check without any labels: from the found place, search back in the first photo. Do we land at the start?
What it needs: torch, timm, numpy, opencv-python. Downloads one recording (2 GB, stores 140 MB)
Run          : python code/match_robot.py
Writes       : data/mug.jpg and data/mug.npz
"""
import cv2
import numpy as np
import torch

from dense import DATA, dense, load
from desk import moments
from match import find, token_at

CLICK, START, VIEWS = (0.222, 0.71), 154, [150, 146, 10, 14, 18, 20, 136]


def same_place(a, b, lens, x, y):
    """Where is the pixel (x, y) of moment a in moment b? Uses depth and cameras. None, if something is in front of it."""
    fx, fy, cx, cy = lens
    z = a["depth"][int(y), int(x)]
    if z < 0.4:
        return None
    room = a["camera"] @ np.array([(x - cx) / fx * z, (y - cy) / fy * z, z, 1])
    p = np.linalg.inv(b["camera"]) @ room
    if p[2] < 0.4:
        return None
    u, v = fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy
    if not (0 <= u < 480 and 0 <= v < 480) or abs(b["depth"][int(v), int(u)] - p[2]) > 0.04:
        return None
    return u, v


if __name__ == "__main__":
    model = load()
    desk, lens = moments("freiburg2_desk")
    start = desk[START]
    click = token_at(dense(model, start["photo"]), *CLICK)
    strip, out = [start["photo"].copy()], {}
    cv2.circle(strip[0], (int(480 * CLICK[0]), int(480 * CLICK[1])), 7, (60, 220, 255), -1)
    for i in VIEWS:
        u, v, s, heat = find(click, dense(model, desk[i]["photo"]))
        out[f"{i}"], out[f"heat/{i}"] = np.array([u, v, s]), heat.numpy()
        strip.append(desk[i]["photo"].copy())
        cv2.circle(strip[-1], (int(480 * u), int(480 * v)), 7, (60, 220, 255), -1)
        print(f"moment {i:3d}: the handle is at ({u:.2f}, {v:.2f}), similarity {s:.2f}")
    cv2.imwrite(str(DATA / "mug.jpg"), np.hstack(strip))
    np.savez_compressed(DATA / "mug.npz", **out)

    # the test: random points of random pairs of moments
    rng, rows, maps = np.random.default_rng(0), [], {}

    def get(i):
        """The tokens of moment i. They are calculated only once."""
        if i not in maps:
            maps[i] = dense(model, desk[i]["photo"])
        return maps[i]

    while len(rows) < 3000:
        i, j = rng.integers(0, len(desk), 2)
        turn = np.degrees(np.arccos(np.clip((np.trace(desk[i]["camera"][:3, :3].T @ desk[j]["camera"][:3, :3]) - 1) / 2, -1, 1)))
        if i == j or turn > 90:
            continue
        points = [(x, y, q) for x, y in rng.uniform(20, 460, (40, 2)) if (q := same_place(desk[i], desk[j], lens, x, y))]
        for x, y, (u, v) in points[:10]:
            fu, fv, _, _ = find(token_at(get(i), x / 480, y / 480), get(j))
            bu, bv, _, _ = find(token_at(get(j), min(fu, 0.999), min(fv, 0.999)), get(i))      # and now the way back
            rows.append((turn, np.hypot(fu * 480 - u, fv * 480 - v), np.hypot(bu * 480 - x, bv * 480 - y) < 24))
    rows = np.array(rows)
    print(f"{len(rows):,} points, {len(maps)} photos. Right means: at most 24 of 480 pixels away")
    for low, high in ((0, 15), (15, 30), (30, 60), (60, 90)):
        r = rows[(rows[:, 0] >= low) & (rows[:, 0] < high)]
        back = r[r[:, 2] > 0]
        print(f"  camera turned by {low:2d} to {high:2d} degrees: {100 * (r[:, 1] < 24).mean():3.0f} % right.   Only points that find their way back ({100 * len(back) / len(r):.0f} %): {100 * (back[:, 1] < 24).mean():3.0f} % right")
