"""Loads ImageNette: 13,394 photos of ten easy names from ImageNet (Apache 2.0, by Jeremy Howard, fast.ai).

The first run downloads about 95 MB through torchvision, cuts a square out of the middle of every photo,
makes it smaller, and keeps the numbers in data/imagenette_96.npz.
"""
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision.datasets import Imagenette

DATA = Path(__file__).resolve().parent.parent / "data"
NAMES = ["fish", "dog", "cassette player", "chain saw", "church", "French horn", "garbage truck", "petrol pump", "golf ball", "parachute"]


def load(size=96):
    """Returns training photos, training answers, test photos and test answers."""
    file = DATA / f"imagenette_{size}.npz"
    if not file.exists():
        parts = []
        for split in ("train", "val"):
            photos = Imagenette(DATA, split=split, size="160px", download=not (DATA / "imagenette2-160").exists())
            x, y = [], []
            for photo, name in photos:
                w, h = photo.size
                s = min(w, h)
                box = ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)
                x.append(np.asarray(photo.convert("RGB").resize((size, size), Image.BICUBIC, box=box)))
                y.append(name)
            parts += [np.stack(x), np.array(y)]
        np.savez(file, x=parts[0], y=parts[1], x_test=parts[2], y_test=parts[3])
    d = np.load(file)
    return d["x"], d["y"], d["x_test"], d["y_test"]


if __name__ == "__main__":
    x, y, x_test, y_test = load()
    print("photos to learn from:", x.shape, "  new photos:", x_test.shape)
    for i, name in enumerate(NAMES):
        print(f"  {name:16s} {(y == i).sum():>5} to learn from  {(y_test == i).sum():>4} new")
