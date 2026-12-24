"""Builds a Laplacian pyramid and goes back without any error, then cleans a noisy photo with two filters.

What it does: shrinks and enlarges a photo, keeps the lost details, and adds them back; compares the Gaussian and
the bilateral filter on a dog with a lot of noise.
What it needs: numpy, opencv-python. Input: data/dog.png.
What to expect: a largest error of 0, and the pictures data/dog_*.png.
"""
from pathlib import Path
import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
img = cv2.resize(cv2.imread(str(DATA / "dog.png")), (512, 512), interpolation=cv2.INTER_AREA)

# ---- one level of the Laplacian pyramid
small = cv2.pyrDown(img)
large = cv2.pyrUp(small)
lost = img.astype(int) - large

back = large + lost
print("largest error:", abs(back - img).max())
print("between -5 and 5:", round(100 * (abs(lost) <= 5).mean()), "%")

# ---- the whole Gaussian pyramid needs only one third more memory
levels = [img]
while levels[-1].shape[0] > 16:
    levels.append(cv2.pyrDown(levels[-1]))
print("sizes:", [p.shape[0] for p in levels], " memory:", round(sum(p.size for p in levels) / img.size, 2))

# ---- noise: Gaussian against bilateral
photo = cv2.imread(str(DATA / "dog.png"))
noisy = np.clip(photo + np.random.RandomState(1).normal(0, 18, photo.shape), 0, 255).astype(np.uint8)
gauss = cv2.GaussianBlur(noisy, (0, 0), 2.2)
bilateral = cv2.bilateralFilter(noisy, 9, 50, 3.0)
for name, picture in (("noisy", noisy), ("gauss", gauss), ("bilateral", bilateral)):
    error = np.sqrt(np.mean((picture.astype(float) - photo) ** 2))
    print(f"{name}: typical error {error:.1f}")
    cv2.imwrite(str(DATA / f"dog_{name}.png"), picture)
