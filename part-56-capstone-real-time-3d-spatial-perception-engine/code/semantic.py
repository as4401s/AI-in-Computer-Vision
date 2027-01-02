"""semantic.py : a semantic Gaussian is a blob that also has a name. Every blob looks into all photos and asks: in whose outline am I?

What it needs:   numpy, torch, opencv-python, and FOLDER/blobs.npz, map.npz, things.json (made by splats.py and map3d.py)
What to expect:  some seconds, and a file names.npz: one number for every blob (-1: no name)

  python semantic.py ../data/table1
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def vote(folder):
    from splats import exact_depth
    folder = Path(folder)
    z, things = np.load(folder / "blobs.npz"), json.load(open(folder / "things.json"))
    depth, _ = exact_depth(z)
    files, votes = sorted(folder.glob("*.jpg")), np.zeros((len(z["means"]), len(things) + 1), np.float32)
    h, w = depth.shape[1:]
    for i, (file, view) in enumerate(zip(files, z["views"])):
        label = np.zeros((h, w), int)                                           # 0: nothing, 1: the first thing, 2: the second one, ...
        cut = np.load(file.with_suffix(".seen.npz"))["cut"]
        for k, t in enumerate(things):
            for photo, number in t["outlines"]:
                if photo == i:
                    mask = np.unpackbits(cut[number], axis=-1)
                    label[cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST) > 0] = k + 1
        cam = z["means"] @ view[:3, :3].T + view[:3, 3]                         # where is every blob in this photo?
        far = np.maximum(cam[:, 2], 1e-6)
        u, v = (cam[:, 0] / far * z["K"][0, 0] + z["K"][0, 2]).astype(int), (cam[:, 1] / far * z["K"][1, 1] + z["K"][1, 2]).astype(int)
        ok = np.flatnonzero((cam[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h))
        ok = ok[np.abs(depth[i, v[ok], u[ok]] - far[ok]) < .02 * far[ok]]       # only if nothing stands in front of it
        votes[ok, label[v[ok], u[ok]]] += 1
    m = np.load(folder / "map.npz")
    metres = m["scale"] * z["means"] @ m["turn"].T + m["shift"]
    for k, t in enumerate(things):                                              # far away behind a thing, nobody can have its name
        votes[((metres < np.array(t["low"]) - .03) | (metres > np.array(t["high"]) + .03)).any(1), k + 1] = 0
    return votes, things


if __name__ == "__main__":
    votes, things = vote(sys.argv[1])
    votes[:, 0] *= .3                                                           # "I see nothing" counts less: the finder often misses a thing
    seen, best = votes.sum(1), votes.argmax(1)
    name = np.where((seen > 1) & (best > 0), best - 1, -1)
    print(f"{len(name)} blobs, {(name >= 0).sum()} have a name")
    for k, t in enumerate(things):
        mine = name == k
        print(f"  {t['name']:16s} {mine.sum():6d} blobs, on average {(votes[mine, k + 1] / seen[mine]).mean() * 100:3.0f} % of the photos agree")
    np.savez_compressed(Path(sys.argv[1]) / "names.npz", name=name.astype(np.int16), votes=votes.astype(np.float16))
