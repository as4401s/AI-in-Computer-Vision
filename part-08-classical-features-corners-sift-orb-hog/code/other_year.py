"""Where the old methods break: the same land, two years later.

What it does : cuts nine pieces out of an aerial photo of 2016 and looks for them in the photo of 2018. Fields and lakes
               look different now. A piece counts as found if at least eight pairs point to the right place
What it needs: numpy and opencv-python
What to expect: ORB finds almost none of the pieces, SIFT finds a few
Run          : python code/other_year.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
old = cv2.imread(str(DATA / "land_2016.jpg"), cv2.IMREAD_GRAYSCALE)
new = cv2.imread(str(DATA / "land_2018.jpg"), cv2.IMREAD_GRAYSCALE)


def found(picture, tool, small, norm):
    """Search nine pieces of the old photo in `picture`. Returns how many of them are found."""
    points, desc = tool.detectAndCompute(picture, None)
    number = 0
    for i in range(9):
        x, y = 60 + (i % 3) * 290, 20 + (i // 3) * 220
        p, d = small.detectAndCompute(old[y: y + 256, x: x + 256], None)
        good = [m for m, n in cv2.BFMatcher(norm).knnMatch(d, desc, k=2) if m.distance < 0.8 * n.distance]
        right = sum(np.hypot(points[m.trainIdx].pt[0] - p[m.queryIdx].pt[0] - x,
                             points[m.trainIdx].pt[1] - p[m.queryIdx].pt[1] - y) < 6 for m in good)
        number += right >= 8
    return int(number)


for name, make, norm in (("ORB", lambda n: cv2.ORB_create(n, fastThreshold=5), cv2.NORM_HAMMING),
                         ("SIFT", lambda n: cv2.SIFT_create(n, contrastThreshold=0.01), cv2.NORM_L2)):
    print(f"{name:4s} in the same photo: {found(old, make(4000), make(600), norm)} of 9,"
          f"  two years later: {found(new, make(4000), make(600), norm)} of 9")
