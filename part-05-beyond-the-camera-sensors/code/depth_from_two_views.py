"""Measure distances with two cameras, like our two eyes.

What it does : takes a real pair of pictures (left and right camera), lets OpenCV search how far every point
               jumps, turns the jumps into metres with Z = f x B / d, and compares them with measured distances
What it needs: numpy, opencv-python and scikit-image (the pair comes with it; some versions download it once)
What to expect: most points are only a few centimetres wrong, and far points are more wrong than near ones
Run          : python code/depth_from_two_views.py
"""
from pathlib import Path

import cv2
import numpy as np
from skimage.data import stereo_motorcycle

DATA = Path(__file__).resolve().parent.parent / "data"

# --- 1. The pair, and the numbers of the two cameras (from the makers of the pictures) ----------------------
left, right, true_jump = stereo_motorcycle()
f, B, offset = 994.978, 0.193001, 31.086        # focal length in pixels, space between the cameras in metres,
#                                                 and the small shift between the middles of the two pictures

# --- 2. How far does every point jump? Compare small blocks along the same row --------------------------------
matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=80, blockSize=5, P1=8 * 3 * 25, P2=32 * 3 * 25,
                                uniquenessRatio=8, speckleWindowSize=100, speckleRange=2)
jump = matcher.compute(left, right).astype(np.float32) / 16      # OpenCV counts in steps of 1/16 pixel

# --- 3. From the jump to the distance ---------------------------------------------------------------------------
found = jump > 0
Z = np.zeros_like(jump)
Z[found] = f * B / (jump[found] + offset)
print("pictures:", left.shape, " points with an answer:", round(100 * float(found.mean())), "%")
print("nearest:", round(float(np.percentile(Z[found], 1)), 2), "m  farthest:", round(float(np.percentile(Z[found], 99)), 2), "m")

# --- 4. How good is it? Compare with the measured jumps ---------------------------------------------------------
known = found & np.isfinite(true_jump) & (true_jump > 0)
Z_true = np.zeros_like(jump)
Z_true[known] = f * B / (true_jump[known] + offset)
error = np.abs(Z - Z_true)
for a, b in [(2, 3), (3, 4), (4, 6)]:
    here = known & (Z_true >= a) & (Z_true < b)
    print(f"between {a} and {b} m: typical error {100 * np.median(error[here]):.1f} cm")

# --- 5. The example of the video ----------------------------------------------------------------------------------
print("1000 x 0.5 / 50 =", 1000 * 0.5 / 50, "m")
for distance in (10, 40):
    print(f"one wrong pixel at {distance} m: {distance**2 / (1000 * 0.5) * 1:.1f} m")

near, far = np.percentile(Z[found], (1, 99))
picture = np.clip((far - Z) / (far - near) * 255, 0, 255).astype(np.uint8)
picture = cv2.applyColorMap(picture, cv2.COLORMAP_TURBO)
picture[~found] = 0
cv2.imwrite(str(DATA / "depth_from_two_views.png"), np.hstack([left[:, :, ::-1], picture]))
print("saved data/depth_from_two_views.png (black = no answer)")
