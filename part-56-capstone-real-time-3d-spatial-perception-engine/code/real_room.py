"""real_room.py : the same three layers in a real office. 48 photos of a real film, other words, no markers, and no robot.

What it needs:   everything that map3d.py and adjust.py need, and the folder ../data/office (see data/README.md)
What to expect:  about ten minutes the first time, and then a list of things, and the distances between them next to the measured ones

  python watch.py ../data/office
  python map3d.py ../data/office; python adjust.py ../data/office
  python real_room.py ../data/office
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from map3d import adjusted, pointmap, things, tidy


def turn(q):
    """A quaternion (x, y, z, w) becomes a 3 x 3 table."""
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    files = sorted(folder.glob("*.jpg"))
    answer = dict(np.load(folder / "pass.npz"))
    if "--first-guess" not in sys.argv:
        answer = adjusted(answer, folder)
    h, w = answer["depth"].shape[1:]
    measured = [cv2.imread(str(f.with_suffix(".depth.png")), cv2.IMREAD_UNCHANGED) / 5000. for f in files]      # the depth camera of the film, in metres
    ratio = [np.median(m[m > 0] / cv2.resize(d, m.shape[::-1])[m > 0]) for m, d in zip(measured, answer["depth"])]
    scale = float(np.median(ratio))                                            # the only number that we take from it
    print(f"1 unit of the network = {scale:.2f} metres")
    maps = [pointmap(d, e, k, scale) for d, e, k in zip(answer["depth"], answer["extrinsics"], answer["intrinsics"])]
    limit = np.percentile(answer["depth_conf"], 20)
    edge = [cv2.dilate((np.abs(cv2.Laplacian(d.astype(np.float32), cv2.CV_32F, ksize=3)) > .05 * d).astype(np.uint8), np.ones((3, 3))) for d in answer["depth"]]
    sure = [(c > limit) & (e == 0) for c, e in zip(answer["depth_conf"], edge)]
    seen = [dict(np.load(f.with_suffix(".seen.npz"))) for f in files]
    words = [str(x) for x in seen[0]["words"]]
    centre = np.median(np.concatenate([m[::9, ::9].reshape(-1, 3) for m in maps]), 0)
    found = tidy(things(seen, maps, sure, lambda p: np.linalg.norm(p - centre, axis=1) < 3.5, words, near=.04, wide=.7), words, len(files))
    truth = json.load(open(folder / "truth.json"))
    for t in found:                                                            # where is it really? the depth camera and the tracking system know it
        places = []
        for photo, number in t["outlines"]:
            mask = cv2.erode(np.unpackbits(seen[photo]["cut"][number], axis=-1), np.ones((9, 9), np.uint8)) > 0
            z = measured[photo]
            ok = mask & (z > 0)
            if ok.sum() > 60:
                v, u = np.nonzero(ok)
                d = z[ok]
                cam = np.stack([(u - 320.1) / 535.4 * d, (v - 247.6) / 539.2 * d, d], 1)
                pose = truth[photo]["pose"]
                places.append(np.median(cam @ turn(pose[3:]).T + pose[:3], 0))
        t["truth"] = np.median(places, 0) if places else None
        ours = [np.median(maps[p][cv2.resize(cv2.erode(np.unpackbits(seen[p]["cut"][n], axis=-1), np.ones((9, 9), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST) > 0], 0) for p, n in t["outlines"]]
        t["place"] = np.nanmedian([o for o in ours if np.isfinite(o).all()], 0)
        print(f"  {t['name']:18s} {t['photos']:2d} photos   {t['votes']}")
    off = []
    for i, a in enumerate(found):
        for b in found[i + 1:]:
            if a["truth"] is not None and b["truth"] is not None:
                d, real = np.linalg.norm(a["place"] - b["place"]), np.linalg.norm(a["truth"] - b["truth"])
                off.append((abs(d - real), real, d, a["name"], b["name"]))
    e = np.array([o[0] for o in off])
    print(f"{len(found)} things, {len(off)} distances: on average {e.mean() * 100:.1f} cm wrong, half of them less than {np.median(e) * 100:.1f} cm")
    for o in sorted(off, key=lambda o: o[1])[:12]:
        print(f"   {o[3]} - {o[4]}: {o[2]:.2f} m, measured {o[1]:.2f} m")
    json.dump([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in t.items()} for t in found], open(folder / "things.json", "w"))
    np.savez_compressed(folder / "room.npz", scale=scale)
