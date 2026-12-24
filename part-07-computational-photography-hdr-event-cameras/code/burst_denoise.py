"""Makes one clean photo from nine noisy ones: a real burst from a phone in a dark room.

What it does: finds how far the hand moved between the photos, moves them back, takes the mean, and measures the noise.
What it needs: numpy, opencv-python. Input: data/burst_crop.npz (raw values of a small part of the photos).
What to expect: the picture slides down by 20 steps, and the noise gets about three times smaller.
Pictures: data/burst_*.png.
"""
from pathlib import Path
import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"

def best_shift(a, b):
    """tries many shifts and returns the one with the smallest sum of differences"""
    a, b = cv2.GaussianBlur(a, (0, 0), 1.2), cv2.GaussianBlur(b, (0, 0), 1.2)
    best = (1e9, 0, 0)
    for dy in range(-4, 24):
        for dx in range(-6, 7):
            moved = np.roll(b, (-dy, -dx), axis=(0, 1))
            best = min(best, (np.abs(a - moved)[30:-30, 30:-30].sum(), dx, dy))
    return best[1:]

def noise(picture):
    """the fine changes in a calm place, without the slow ones"""
    fine = picture - cv2.GaussianBlur(picture, (0, 0), 4)
    return fine[60:100, 180:220].std()

frames = np.load(DATA / "burst_crop.npz")["raw"].astype(np.float32)[:, 1]     # nine photos, only the green pixels

ref = frames[0]
total = ref.copy()
for f in frames[1:]:
    dx, dy = best_shift(ref, f)
    print("the hand moved by", dx, dy)
    total += np.roll(f, (-dy, -dx), axis=(0, 1))
clean = total / len(frames)

before, after = noise(ref), noise(clean)
print("noise:", before.round(1), "->", after.round(1))
print("times cleaner:", (before / after).round(1))

show = lambda p: (np.clip((p - 64) / 959 * 5, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
cv2.imwrite(str(DATA / "burst_one.png"), show(ref))
cv2.imwrite(str(DATA / "burst_mean_without_alignment.png"), show(frames.mean(0)))
cv2.imwrite(str(DATA / "burst_clean.png"), show(clean))
