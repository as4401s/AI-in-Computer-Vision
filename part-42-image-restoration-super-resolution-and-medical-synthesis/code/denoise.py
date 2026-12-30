"""denoise.py : the old way and the learned way. The same noisy photos, five answers.

  mean of 3 x 3        every pixel becomes the mean of its neighbours
  Gaussian blur        a mean, too, but near neighbours count more. We take the best size
  non-local means      looks for similar small patches everywhere in the photo, and takes their mean. The best of the old ways here
  DnCNN                our small network, trained with clean photos
  Noise2Noise          the same network, but it has never seen a clean photo

What it needs:   numpy, opencv-python, torch, data/out/dncnn_clean.pt, data/out/dncnn_noisy.pt
What to expect:  a table after about ten seconds, and data/out/denoised.png
"""
import sys

import cv2
import numpy as np

from breaking import noise
from dncnn import clean_up, trained
from metrics import psnr, ssim
from test_photos import NAMES, photo, save

how_much = float(sys.argv[1]) if len(sys.argv) > 1 else 25
to8 = lambda x: (x.clip(0, 1) * 255).round().astype(np.uint8)
ways = {
    "nothing": lambda x: x,
    "mean of 3 x 3": lambda x: cv2.blur(x, (3, 3)),
    "Gaussian blur": lambda x: cv2.GaussianBlur(x, (0, 0), 1. if how_much < 40 else 1.5),
    "non-local means": lambda x: cv2.fastNlMeansDenoisingColored(to8(x), None, how_much * .9, how_much * .9, 5, 21).astype(np.float32) / 255,
    "DnCNN": lambda x: clean_up(trained("clean"), x),
    "Noise2Noise": lambda x: clean_up(trained("noisy"), x),
}
rng, photos = np.random.default_rng(0), [photo(n) for n in NAMES]
noisy = [noise(p, how_much, rng) for p in photos]
print(f"noise {how_much:.0f} of 255, the mean of {len(photos)} photos")
for name, way in ways.items():
    clean = [way(x) for x in noisy]
    print(f"{name:16s} PSNR {np.mean([psnr(p, c) for p, c in zip(photos, clean)]):.1f} dB   SSIM {np.mean([ssim(p, c) for p, c in zip(photos, clean)]):.2f}")
    if name == "DnCNN":
        save("denoised.png", photos[0], noisy[0], clean[0])
