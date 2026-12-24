"""Three photos become one wide picture.

What it does : matches the left and the right photo with the middle one (ORB, ratio test, RANSAC), bends them with
               the homography, and blends the seams softly
What it needs: numpy and opencv-python
What to expect: more than nine out of ten matches survive RANSAC, and the picture is about twice as wide as one photo
Run          : python code/panorama.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def homography(src, dst):
    """Find the 3 x 3 table that puts the photo `src` on top of the photo `dst`."""
    orb = cv2.ORB_create(2000)
    ps, ds = orb.detectAndCompute(src, None)
    pd, dd = orb.detectAndCompute(dst, None)
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(ds, dd, k=2)
    good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
    xy_s = np.float32([ps[m.queryIdx].pt for m in good])
    xy_d = np.float32([pd[m.trainIdx].pt for m in good])
    H, ok = cv2.findHomography(xy_s, xy_d, cv2.RANSAC, 4)
    print("matches:", len(good), " kept by RANSAC:", int(ok.sum()))
    return H


# --- 1. Read the photos. The middle one stays as it is ---------------------------------------------------------------
left, middle, right = [cv2.imread(str(DATA / f"pano_{i}.jpg")) for i in (1, 2, 3)]
cv2.setRNGSeed(1)
H_left = homography(left, middle)
H_right = homography(right, middle)

# --- 2. A larger canvas, and a shift, so that nothing gets a negative place ----------------------------------------------
h, w = middle.shape[:2]
size, shift = (1560, 620), np.array([[1.0, 0, 430], [0, 1, 70], [0, 0, 1]])

# --- 3. Bend every photo onto the canvas, together with a soft weight (large in the middle of a photo) ---------------------
soft = np.minimum.outer(np.minimum(np.arange(h), np.arange(h)[::-1]) + 1, np.minimum(np.arange(w), np.arange(w)[::-1]) + 1)
soft = np.dstack([soft] * 3).astype(np.float32)                     # the same weight for blue, green and red
total, weight = np.zeros((size[1], size[0], 3)), np.zeros((size[1], size[0], 3))
for photo, H in ((left, H_left), (middle, np.eye(3)), (right, H_right)):
    place = shift @ H
    k = cv2.warpPerspective(soft, place, size)
    bent = cv2.warpPerspective(photo, place, size)
    total += k * bent
    weight += k

weight = np.maximum(weight, 1e-6)                                   # places without any photo: do not divide by zero
panorama = total / weight
print("one photo:", middle.shape, " panorama:", panorama.shape)
if __name__ == "__main__":
    print("the table of the left photo:")
    print(np.round(H_left, 4))
    cv2.imwrite(str(DATA / "panorama.jpg"), panorama.astype(np.uint8))
    print("saved data/panorama.jpg")
