"""watermark.py : a hidden mark in an invented picture. Nobody sees it, but a computer with the right key finds it.

The key makes a secret pattern of small plus and minus numbers. We add it to the picture, only 2 of 255 steps strong.
To find it, we ask: do the small differences in this picture go up and down like the secret pattern?

What it needs:   numpy, pillow and a photo (data/photo.jpg)
What to expect:  a few seconds
"""
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"


def pattern(key, shape):
    """Plus one or minus one for every block of 4 x 4 pixels. The key decides."""
    small = np.random.default_rng(key).choice([-1., 1.], (shape[0] // 4 + 1, shape[1] // 4 + 1))
    return small.repeat(4, 0).repeat(4, 1)[:shape[0], :shape[1]]


def mark(picture, key, strong=2.):
    return np.clip(np.round(picture + strong * pattern(key, picture.shape)[..., None]), 0, 255).astype(np.uint8)


def find(picture, key):
    """How well does the picture fit to the pattern? Without the mark it is about 0, with a spread of 1."""
    g = picture.astype(float).mean(2)
    g = g[:g.shape[0] // 4 * 4, :g.shape[1] // 4 * 4].reshape(g.shape[0] // 4, 4, -1, 4).mean((1, 3))
    around = sum(np.roll(g, s, (0, 1)) for s in ((0, 1), (0, -1), (1, 0), (-1, 0))) / 4
    d = np.clip(g - around, -6, 6)                                         # only the fine differences
    small = np.random.default_rng(key).choice([-1., 1.], (picture.shape[0] // 4 + 1, picture.shape[1] // 4 + 1))[:g.shape[0], :g.shape[1]]
    return float((d * small).sum() / np.sqrt((d ** 2).sum()))


def jpeg(picture, quality):
    f = io.BytesIO()
    Image.fromarray(picture).save(f, "JPEG", quality=quality)
    return np.array(Image.open(f))


if __name__ == "__main__":
    photo = np.array(Image.open(sys.argv[1] if len(sys.argv) > 1 else DATA / "photo.jpg").convert("RGB"))
    marked = mark(photo, 39)
    print(f"photo {photo.shape}, every pixel changes by 2 of 255")
    print(f"without the mark:            {find(photo, 39):6.1f}")
    print(f"with the mark, right key:    {find(marked, 39):6.1f}")
    print(f"with the mark, wrong key:    {find(marked, 40):6.1f}")
    print(f"saved as JPEG, quality 75:   {find(jpeg(marked, 75), 39):6.1f}")
    print(f"saved as JPEG, quality 30:   {find(jpeg(marked, 30), 39):6.1f}")
    w = Image.fromarray(marked)
    half = np.array(w.resize((w.width // 2, w.height // 2)).resize(w.size))
    print(f"made small and large again:  {find(half, 39):6.1f}")
    print(f"moved by 2 pixels:           {find(np.roll(marked, 2, 1), 39):6.1f}")
