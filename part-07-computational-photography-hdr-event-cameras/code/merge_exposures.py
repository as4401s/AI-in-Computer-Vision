"""Merges five photos with different exposure times into one map of the real light, and brings it back to a screen.

What it does: merges the photos with weights (after Debevec and Malik, 1997), compares the result with the true light,
finds the response curve of the camera from the photos alone, and makes three pictures for a screen.
What it needs: numpy, opencv-python. Input: data/exposure_0.jpg to exposure_4.jpg and data/true_light.npz.
What to expect: the numbers of the video, and the pictures data/screen_*.jpg.
"""
from pathlib import Path
import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"

# ---- the merge
times = [1/256, 1/32, 1/4, 2, 16]
top = bottom = 0
for i, t in enumerate(times):
    Z = cv2.imread(str(DATA / f"exposure_{i}.jpg")) / 255
    w = 1 - abs(2 * Z - 1) + 1e-6            # the tent
    top = top + w * Z**2.2 / t
    bottom = bottom + w
E = top / bottom

bright, dark = np.percentile(E.mean(2), (99.9, 0.1))
print(round(bright / dark, -3))

# ---- compare with the true light of the place
true = np.load(DATA / "true_light.npz")["light"].astype(float)[..., ::-1]      # blue, green, red like OpenCV
error = lambda e: np.abs(e.mean(2) / np.maximum(true.mean(2), 1e-4) - 1)
print(f"middle error {100 * np.median(error(E)):.1f} %")
for i, t in enumerate(times):
    Z = cv2.imread(str(DATA / f"exposure_{i}.jpg")) / 255
    print(f"photo {i} alone: right for {100 * (error(Z**2.2 / t) < 0.1).mean():.0f} % of the pixels")
print(f"merged: right for {100 * (error(E) < 0.1).mean():.0f} % of the pixels (right means: within 10 percent)")

# ---- find the response curve from the photos alone
photos = [cv2.imread(str(DATA / f"exposure_{i}.jpg")) for i in range(5)]
curve = cv2.createCalibrateDebevec(samples=120, lambda_=20).process(photos, np.array(times, np.float32))[:, 0, 1]
model = (np.arange(256) / 255) ** 2.2
curve *= np.exp(np.mean(np.log(model[60:200] / curve[60:200])))          # the method finds the curve up to one factor
print(f"response curve: largest difference {100 * np.abs(curve[20:235] / model[20:235] - 1).max():.0f} %")

# ---- back to a screen, in three ways
L = E.mean(2, keepdims=True)
L = L * 0.18 / np.exp(np.log(L + 1e-4).mean())               # a middle grey for the middle brightness
to_file = lambda v: (np.clip(v, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
color = (E / E.mean(2, keepdims=True)) ** 0.85
cv2.imwrite(str(DATA / "screen_simple.jpg"), to_file(color * L / (1 + L)))

log = np.log10(L[..., 0]).astype(np.float32)
base = cv2.bilateralFilter(log, -1, 0.4, 17)                 # large areas: window bright, room dark
detail = log - base                                          # small things: wood and glass
squeeze = np.log10(60) / (np.percentile(base, 99.8) - np.percentile(base, 1))
out = 10 ** ((base - np.percentile(base, 99.8)) * squeeze + detail)
cv2.imwrite(str(DATA / "screen_local.jpg"), to_file(color * out[..., None] * 1.15))

fusion = cv2.createMergeMertens().process(photos[1:])
cv2.imwrite(str(DATA / "screen_fusion.jpg"), (np.clip(fusion, 0, 1) * 255).astype(np.uint8))
