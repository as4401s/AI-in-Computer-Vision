"""prepare.py : PandaSet becomes small samples for the training: features of six photos, the laser from above, cars and road.

What it needs:   torch, transformers, pandas, pillow, numpy, and the internet (it reads about 6 GB and writes about 300 MB)
What to expect:  about 40 minutes for all streets. You can stop it and start it again

  python prepare.py            # all streets with labels
  python prepare.py 043 119    # only these streets
"""
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

from lift_splat import CELL, DATA, HALF, SIZE, STEP
from pandaset import CAMERAS, VEHICLES, Street

STREETS = """001 002 003 005 011 013 015 016 017 019 021 023 024 027 028 029 030 032 033 034 035 037 038 039 040 041 042 043 044 046
052 053 054 056 057 058 064 065 066 067 069 070 071 072 073 077 078 080 084 088 089 090 094 095 097 098 101 102 103 105 106 109 110 112
113 115 116 117 119 120 122 123 124 139 149 158""".split()
ROAD, NOT_ROAD = [7, 8, 9, 10], [5, 11, 41, 42, 35, 36]                  # numbers of the classes in PandaSet
WIDTH, HEIGHT = 560, 308                                                 # 40 x 22 patches of 14 pixels
MEAN, SPREAD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


def small(photo):
    return photo.resize((560, 315)).crop((0, 3, 560, 311))


def lens_table(k):
    s = 560 / 1920
    return np.array([[k["fx"] * s, 0, k["cx"] * s], [0, k["fy"] * s, k["cy"] * s - 3], [0, 0, 1]], np.float32)


@torch.no_grad()
def features(net, photos):
    """DINOv2-small gives 384 numbers for every patch. It stays as it is; we only train what comes after it."""
    x = np.stack([(np.asarray(p, np.float32) / 255 - MEAN) / SPREAD for p in photos]).transpose(0, 3, 1, 2)
    return net(torch.from_numpy(x), interpolate_pos_encoding=True).last_hidden_state[:, 1:].numpy()


def seen_distance(points, lens, cam):
    """The nearest laser point in every patch, in whole metres. 0 means: no point."""
    out = np.zeros((6, HEIGHT // STEP, WIDTH // STEP), np.uint8)
    for i in range(6):
        p = points @ cam[i, :3, :3].T + cam[i, :3, 3]
        p = p[p[:, 2] > 1.5]
        u, v = lens[i, 0, 0] * p[:, 0] / p[:, 2] + lens[i, 0, 2], lens[i, 1, 1] * p[:, 1] / p[:, 2] + lens[i, 1, 2]
        ok = (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
        near = np.full(out[i].shape, 999.)
        np.minimum.at(near, ((v[ok] // STEP).astype(int), (u[ok] // STEP).astype(int)), p[ok, 2])
        out[i] = np.where(near < 999, np.clip(np.round(near), 1, 255), 0)
    return out


def place(xy):
    return np.floor((xy + HALF) / CELL).astype(int)


def sample(net, base, street, t):
    photos = [small(street.photo(c, t)) for c in CAMERAS]
    points, light, which, classes = street.points(t, labels=True)
    spin, bright = points[which == 0], light[which == 0]
    lens = np.stack([lens_table(street.lens[c]) for c in CAMERAS])
    cam = np.stack([street.camera_from_car(c, t) for c in CAMERAS]).astype(np.float32)
    ground = np.percentile(spin[np.hypot(spin[:, 0], spin[:, 1]) < 15][:, 2], 8)
    # the laser from above: ten layers of half a metre, and the mean brightness
    c, z = place(spin[:, :2]), np.floor((spin[:, 2] - ground + .5) / .5).astype(int)
    ok = ((c >= 0) & (c < SIZE)).all(1) & (z >= 0) & (z < 10)
    layers, total, number = np.zeros((10, SIZE, SIZE), np.uint8), np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    layers[z[ok], c[ok, 1], c[ok, 0]] = 1
    np.add.at(total, (c[ok, 1], c[ok, 0]), bright[ok]), np.add.at(number, (c[ok, 1], c[ok, 0]), 1)
    # the cars, but only those that the laser has touched at least five times
    car = Image.new("L", (SIZE, SIZE))
    for label, q, low, high in street.boxes(t):
        if label in VEHICLES:
            r, a, b = spin[:, :2] - q.mean(0), (q[1] - q[0]) / 2, (q[2] - q[1]) / 2
            hit = (abs(r @ a) <= a @ a * 1.1) & (abs(r @ b) <= b @ b * 1.1) & (spin[:, 2] > low + .2) & (spin[:, 2] < high + .2)
            if hit.sum() >= 5:
                ImageDraw.Draw(car).polygon([tuple((p + HALF) / CELL - .5) for p in q], fill=1)
    # the road: in every cell, are there more points on the road or on something else?
    yes, no, c = np.zeros((SIZE, SIZE)), np.zeros((SIZE, SIZE)), place(points[:, :2])
    ok, r, n = ((c >= 0) & (c < SIZE)).all(1), np.isin(classes, ROAD), np.isin(classes, NOT_ROAD)
    np.add.at(yes, (c[ok & r, 1], c[ok & r, 0]), 1), np.add.at(no, (c[ok & n, 1], c[ok & n, 0]), 1)
    f = np.clip((features(net, photos) - base["mu"]) @ base["B"].T / base["sc"] * 127, -127, 127).astype(np.int8)
    return dict(F=f, K=lens, E=cam, dep=seen_distance(points, lens, cam), bev=np.packbits(layers),
                it=np.clip(total / np.maximum(number, 1), 0, 255).astype(np.uint8), car=np.packbits(np.array(car)),
                road=np.where(yes + no == 0, 0, np.where(yes > no, 1, 2)).astype(np.uint8), gr=np.float32(ground))


if __name__ == "__main__":
    from transformers import AutoModel                      # only needed here
    net = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    folder = DATA / "samples"
    folder.mkdir(exist_ok=True)
    if not (folder / "base.npy").exists():                               # 384 numbers -> 96, the same rule for all streets
        a = np.concatenate([features(net, [small(Street(n).photo(c, 20)) for c in CAMERAS]).reshape(-1, 384) for n in ("001", "032", "066", "089", "115")])
        base = np.linalg.svd(a - a.mean(0), full_matrices=False)[2][:96]
        np.save(folder / "base.npy", dict(mu=a.mean(0), B=base, sc=np.percentile(np.abs((a - a.mean(0)) @ base.T), 99.8, axis=0)), allow_pickle=True)
    base = np.load(folder / "base.npy", allow_pickle=True).item()
    for name in sys.argv[1:] or STREETS:
        street = Street(name)
        for t in range(5, 80, 10):
            if not (folder / f"{name}_{t:02d}.npz").exists():
                np.savez_compressed(folder / f"{name}_{t:02d}.npz", **sample(net, base, street, t))
        print(name, "ready", flush=True)
