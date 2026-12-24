"""The three steps of SIFT: scale space, orientation, descriptor.

What it does : blurs a real photo more and more, subtracts neighbours (difference of Gaussians), looks for places that
               beat all 26 neighbours, and then uses the full SIFT of OpenCV on two photos of the same street
What it needs: numpy and opencv-python
What to expect: every keypoint gets a place, a size, an angle, and 128 numbers
Run          : python code/sift_steps.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
grey_a = cv2.imread(str(DATA / "leuvenA.jpg"), cv2.IMREAD_GRAYSCALE)
grey_b = cv2.imread(str(DATA / "leuvenB.jpg"), cv2.IMREAD_GRAYSCALE)

# --- 1. Scale space: the same photo, more and more blurred -------------------------------------------------------------
grey = grey_a.astype(np.float32) / 255
sigmas = [1.6 * 2 ** (i / 3) for i in range(9)]
blurred = np.stack([cv2.GaussianBlur(grey, (0, 0), s) for s in sigmas])

# --- 2. Difference of Gaussians: subtract every picture from the next one -------------------------------------------------
dog = blurred[1:] - blurred[:-1]
print("blur:", [round(s, 1) for s in sigmas])
print("stack of differences:", dog.shape)

# --- 3. A keypoint beats all of its 26 neighbours: 8 around it, 9 one level up, 9 one level down ----------------------------
count = 0
for level in range(1, len(dog) - 1):
    block = dog[level - 1: level + 2]
    highest = np.max([cv2.dilate(b, np.ones((3, 3))) for b in block], axis=0)
    lowest = np.min([cv2.erode(b, np.ones((3, 3))) for b in block], axis=0)
    here = ((dog[level] == highest) | (dog[level] == lowest)) & (np.abs(dog[level]) > 0.02)
    count += int(here.sum())
    print(f"blur {sigmas[level]:4.1f}: {int(here.sum())} places")
print("all together:", count)

# --- 4. The whole SIFT: with precise places, without weak edges, with orientation and descriptor -------------------------------
sift = cv2.SIFT_create(2000)
points_a, desc_a = sift.detectAndCompute(grey_a, None)
points_b, desc_b = sift.detectAndCompute(grey_b, None)
print("SIFT keypoints:", len(points_a), len(points_b), " descriptors:", desc_a.shape)
p = max(points_a, key=lambda q: q.response)
print(f"the strongest one: place ({p.pt[0]:.0f}, {p.pt[1]:.0f}), size {p.size:.1f}, angle {p.angle:.0f} degrees")

# --- 5. Match them with the same two tests as before ----------------------------------------------------------------------------
pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(desc_a, desc_b, k=2)
good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
xy_a = np.float32([points_a[m.queryIdx].pt for m in good])
xy_b = np.float32([points_b[m.trainIdx].pt for m in good])
cv2.setRNGSeed(1)
H, ok = cv2.findHomography(xy_a, xy_b, cv2.RANSAC, 4)
print("after the ratio test:", len(good), " RANSAC keeps:", int(ok.sum()))
