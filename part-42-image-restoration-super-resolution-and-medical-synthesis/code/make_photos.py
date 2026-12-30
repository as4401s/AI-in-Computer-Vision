"""make_photos.py : puts your own photos into data/photos.npy, so that you can train dncnn.py yourself.

  python make_photos.py folder_with_photos

We trained with 444 pieces from the frames of films. We may not pass these films on, so please take your own photos. A few hundred are enough.

What it needs:   opencv-python, numpy
"""
import sys
from pathlib import Path

import cv2
import numpy as np

DATA, SIZE = Path(__file__).resolve().parents[1] / "data", 256

if __name__ == "__main__":
    out = []
    for path in sorted(Path(sys.argv[1]).rglob("*")):
        x = cv2.imread(str(path)) if path.suffix.lower() in (".jpg", ".jpeg", ".png") else None
        if x is None or min(x.shape[:2]) < SIZE:
            continue
        h, w = x.shape[:2]
        k = max(1., min(h, w) / 540)                                              # smaller photos have less noise of their own
        x = cv2.resize(x, (round(w / k), round(h / k)), interpolation=cv2.INTER_AREA)
        h, w = x.shape[:2]
        for y0, x0 in {(0, 0), (h - SIZE, w - SIZE), ((h - SIZE) // 2, (w - SIZE) // 2)}:
            out.append(x[y0:y0 + SIZE, x0:x0 + SIZE])
    np.save(DATA / "photos.npy", np.stack(out))
    print(f"{len(out)} pieces of {SIZE} x {SIZE} pixels")
