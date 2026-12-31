"""shelf_world.py : a tiny warehouse. Small pictures of parcels on a floor, with questions and answers.

  python shelf_world.py        writes data/out/shelf.png: twelve pictures, and prints their questions and answers

Every picture has 96 x 96 pixels and one to five parcels. A question asks for one of them, and the answer points at it.
What it needs:   numpy, pillow
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
SIZE = 96
COLOURS = {"red": (205, 58, 46), "blue": (46, 104, 205), "green": (52, 152, 88), "yellow": (232, 190, 52), "brown": (164, 116, 68), "white": (232, 232, 228)}
SHAPES = ["box", "tube", "bag"]
yy, xx = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5, indexing="ij")


def inside(shape, cx, cy, r):
    """how much of every pixel is covered by the parcel, from 0 to 1"""
    x, y = (xx - cx) / r, (yy - cy) / r
    d = {"box": np.maximum(np.abs(x), np.abs(y) * 1.25), "tube": np.maximum(np.abs(x) * 2.2, np.abs(y)), "bag": np.sqrt(x ** 2 + y ** 2) * 1.05}[shape]
    return np.clip((1 - d) * r + 0.5, 0, 1)


def picture(rng, parcels=None):
    """returns the picture (96 x 96 x 3, numbers from 0 to 1) and the list of parcels: colour, shape, x, y, radius"""
    n = parcels or int(rng.integers(1, 6))
    found, names = [], [(c, s) for c in COLOURS for s in SHAPES]
    for k in rng.permutation(len(names))[:n]:                       # every pair of colour and shape is there only once
        for _ in range(50):
            r = rng.uniform(8, 13)
            x, y = rng.uniform(r + 2, SIZE - r - 2, 2)
            if all(np.hypot(x - q[2], y - q[3]) > r + q[4] + 1 for q in found):
                found.append((*names[k], x, y, r))
                break
    floor = 0.42 + 0.03 * ((xx // 24 + yy // 24) % 2) + rng.normal(0, 0.012, (SIZE, SIZE))
    im = np.repeat(floor[..., None], 3, -1) * np.array([1.0, 1.0, 1.04])
    for c, s, x, y, r in found:
        shade = inside(s, x + 2.2, y + 2.8, r)[..., None] * 0.45
        im = im * (1 - shade)
        cover = inside(s, x, y, r)[..., None]
        light = 1.08 - 0.22 * ((xx - x) / r + (yy - y) / r)[..., None] * 0.5
        im = im * (1 - cover) + cover * np.array(COLOURS[c]) / 255 * light
        if s == "box":                                              # a strip of tape
            im = np.where((np.abs(xx - x) < 1.2)[..., None] & (cover > 0.9), im * 0.75, im)
    return np.clip(im, 0, 1).astype(np.float32), found


if __name__ == "__main__":
    from PIL import Image
    rng = np.random.default_rng(1)
    out = HERE / "data/out"
    out.mkdir(parents=True, exist_ok=True)
    ims = []
    for _ in range(12):
        im, found = picture(rng)
        ims.append(im)
        c, s, x, y, _ = found[0]
        print(f"where is the {c} {s} ?   x {x:.0f}  y {y:.0f}")
    Image.fromarray((np.vstack([np.hstack(ims[i:i + 6]) for i in (0, 6)]) * 255).astype(np.uint8)).resize((1152, 384), 0).save(out / "shelf.png")
