"""prepare_objects.py : the scanned things of the YCB-Video data set become clouds of 30,000 coloured points.

What it needs:   numpy, pillow, the internet (170 MB from the BOP benchmark, MIT licence), or a folder with the models
What to expect:  data/objects/01.npz ... 21.npz, about 10 MB

  python prepare_objects.py            # download
  python prepare_objects.py FOLDER     # 01.ply, 01.png ... are already there
"""
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
LINK = "https://huggingface.co/datasets/bop-benchmark/ycbv/resolve/main/ycbv_models.zip"


def read_ply(text):
    """The file is plain text: first the corners (place, normal, place in the picture), then the triangles."""
    head, body = text.split("end_header\n", 1)
    count = {l.split()[1]: int(l.split()[2]) for l in head.splitlines() if l.startswith("element")}
    lines = body.split("\n")
    corner = np.array([l.split()[:8] for l in lines[:count["vertex"]]], np.float32)
    face = np.array([l.split()[1:4] for l in lines[count["vertex"]:count["vertex"] + count["face"]]], np.int64)
    return corner, face


def cloud(corner, face, picture, n=30000, seed=0):
    """Random points on the surface. Large triangles get more points."""
    rng = np.random.default_rng(seed)
    p = corner[face]                                                     # triangles x 3 corners x 8 numbers
    size = np.linalg.norm(np.cross(p[:, 1, :3] - p[:, 0, :3], p[:, 2, :3] - p[:, 0, :3]), axis=1)
    k = rng.choice(len(p), n, p=size / size.sum())
    u, v = rng.random((2, n, 1))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    q = p[k, 0] + u * (p[k, 1] - p[k, 0]) + v * (p[k, 2] - p[k, 0])
    h, w = picture.shape[:2]
    colour = picture[np.clip(((1 - q[:, 7]) * h).astype(int), 0, h - 1), np.clip((q[:, 6] * w).astype(int), 0, w - 1)]
    normal = q[:, 3:6] / np.linalg.norm(q[:, 3:6], axis=1, keepdims=True).clip(1e-6)
    return q[:, :3].astype(np.float32), normal.astype(np.float32), colour


if __name__ == "__main__":
    (DATA / "objects").mkdir(parents=True, exist_ok=True)
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
        read = lambda name: (folder / name).read_bytes()
        info = json.loads(read("info.json"))
        names = lambda i: (f"{i:02d}.ply", f"{i:02d}.png")
    else:
        file = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(LINK).read()))
        read = file.read
        info = json.loads(read("models/models_info.json"))
        names = lambda i: (f"models/obj_{i:06d}.ply", f"models/obj_{i:06d}.png")
    for i in range(1, 22):
        a, b = names(i)
        points, normal, colour = cloud(*read_ply(read(a).decode()), np.array(Image.open(io.BytesIO(read(b))).convert("RGB")))
        middle = (points.max(0) + points.min(0)) / 2
        same = any("symm" in k for k in info[str(i)])                     # looks the same after a turn
        np.savez_compressed(DATA / "objects" / f"{i:02d}.npz", points=np.round(points * 50).astype(np.int16), normal=np.round(normal * 127).astype(np.int8),
                            colour=colour, diameter=np.float32(info[str(i)]["diameter"]), middle=middle, symmetric=same)
        print(i, "points", points.shape, "diameter", round(info[str(i)]["diameter"]), "mm", "symmetric" if same else "")
