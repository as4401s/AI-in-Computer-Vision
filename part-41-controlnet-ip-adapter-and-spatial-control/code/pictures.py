"""pictures.py : a white canvas with one, two or three butterflies, anywhere, in any size, and turned. And the line drawing of it.

The painter of part 40 has only seen large butterflies in the middle. Here, the drawing says where they are.

  963 butterflies of the Smithsonian Institution (CC0), 128 x 128 pixels, with a sentence for every photo

What it needs:   torch, numpy, pillow, opencv-python, data/butterflies.tar.gz (in this folder)
"""
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
try:
    import cv2                                          # only for the canvases and the line drawings
except ImportError:
    cv2 = None


def load():
    """All photos (numbers from 0 to 255), a mask for every photo, and all sentences."""
    folder = DATA / "butterflies"
    if not folder.exists():
        with tarfile.open(DATA / "butterflies.tar.gz") as t:
            t.extractall(folder, filter="data")
    text = json.loads((folder / "butterfly.json").read_text())
    photos = np.stack([np.asarray(Image.open(folder / "butterfly" / f"{k}.jpg")) for k in sorted(text)])
    return photos, np.stack([mask_of(p) for p in photos]), [text[k] for k in sorted(text)]


def mask_of(photo):
    """Where is the butterfly? Everything that is not white, without holes and without small dust."""
    m = (photo.min(2) < 236).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    lines, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    big = max(cv2.contourArea(c) for c in lines)
    cv2.drawContours(out, [c for c in lines if cv2.contourArea(c) > .08 * big], -1, 1, -1)
    return out


def outline(mask):
    """The line drawing: only the edge of the mask, two pixels wide."""
    lines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, lines, -1, 255, 2, cv2.LINE_AA)
    return (out > 100).astype(np.uint8) * 255


def place(canvas, mask, photo, its_mask, size, angle, x, y):
    """Puts one butterfly on the canvas. size: 1 = as large as in the photo; angle in degrees; x, y: its middle, in pixels."""
    m = cv2.getRotationMatrix2D((64, 64), angle, size)
    m[:, 2] += x - 64, y - 64
    how = cv2.INTER_AREA if size < .7 else cv2.INTER_CUBIC
    small = cv2.GaussianBlur(photo, (0, 0), .45 / size) if size < .8 else photo          # no wild pixels when it gets small
    p = cv2.warpAffine(small, m, (128, 128), flags=how, borderValue=(255, 255, 255))
    a = cv2.warpAffine(its_mask * 255, m, (128, 128), flags=cv2.INTER_LINEAR)
    soft = cv2.GaussianBlur(a, (3, 3), 0)[..., None] / 255.
    return (canvas * (1 - soft) + p * soft).astype(np.uint8), np.maximum(mask, (a > 127).astype(np.uint8))


def scene(photos, masks, which, rng):
    """A canvas with the butterflies `which`, somewhere, without touching each other. Returns the picture and the mask."""
    canvas, mask = np.full((128, 128, 3), 255, np.uint8), np.zeros((128, 128), np.uint8)
    n = len(which)
    for i in which:
        for _ in range(12):
            size = rng.uniform(.55, 1.) if n == 1 else rng.uniform(.4, .6) if n == 2 else rng.uniform(.36, .48)
            half = 64 * size
            x, y = (rng.uniform(half * .92, 128 - half * .92) if half < 64 else 64 for _ in range(2))
            new, m = place(canvas, np.zeros_like(mask), photos[i], masks[i], size, rng.uniform(-40, 40), x, y)
            if not (cv2.dilate(m, np.ones((5, 5), np.uint8)) & mask).any():
                canvas, mask = new, mask | m
                break
    return canvas, mask


def to_net(x):
    """0 .. 255 becomes -1 .. 1, and the colours come first."""
    return torch.from_numpy(np.ascontiguousarray(x)).float().permute(0, 3, 1, 2) / 127.5 - 1


def to_hint(lines):
    """The line drawing for the network: 1 on a line, 0 on the paper."""
    return torch.from_numpy(np.ascontiguousarray(lines)).float()[:, None] / 255


def sheet(x, columns, name):
    """Saves many pictures (-1 .. 1) as one large picture."""
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().cpu()
    n, c, h, w = x.shape
    rows = n // columns
    x = x[:rows * columns].reshape(rows, columns, c, h, w).permute(0, 3, 1, 4, 2).reshape(rows * h, columns * w, c).numpy()
    (DATA / "out").mkdir(parents=True, exist_ok=True)
    Image.fromarray(x).save(DATA / "out" / name, quality=95)


if __name__ == "__main__":
    photos, masks, text = load()
    rng, a = np.random.default_rng(0), []
    for k in range(20):
        p, m = scene(photos, masks, rng.integers(0, len(photos), 1 + k % 3), rng)
        a.append((p, np.repeat(255 - outline(m)[..., None], 3, 2)))
    sheet(torch.cat([to_net(np.stack([q[i] for q in a[k:k + 10]])) for k in (0, 10) for i in (0, 1)]), 10, "pictures.jpg")
    print(photos.shape, len(text), "sentences; data/out/pictures.jpg shows canvases and their line drawings")
