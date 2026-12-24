"""Match two tourist photos of the same street, without any neural network.

What it does : finds keypoints with ORB in both photos, compares their descriptors, throws away unclear pairs with
               the ratio test, and lets RANSAC decide which pairs belong together
What it needs: numpy and opencv-python
What to expect: about 2,000 keypoints in each photo, 164 clear pairs, and 123 of them agree on one plane
Run          : python code/orb_match.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"

# --- 1. The two photos of the same place -------------------------------------------------------------------------
a = cv2.imread(str(DATA / "leuvenA.jpg"))
b = cv2.imread(str(DATA / "leuvenB.jpg"))

# --- 2. Keypoints and descriptors -----------------------------------------------------------------------------------
orb = cv2.ORB_create(2000)
points_a, desc_a = orb.detectAndCompute(a, None)
points_b, desc_b = orb.detectAndCompute(b, None)
print("keypoints:", len(points_a), len(points_b), " descriptors:", desc_a.shape, desc_a.dtype)

# --- 3. For every descriptor, the two most similar ones in the other photo ---------------------------------------------
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
pairs = matcher.knnMatch(desc_a, desc_b, k=2)

# --- 4. The ratio test: the best one has to be clearly better than the second one ----------------------------------------
good = [m for m, n in pairs if m.distance < 0.75 * n.distance]
print("after the ratio test:", len(good))

# --- 5. RANSAC: which pairs agree on one common movement? ------------------------------------------------------------------
xy_a = np.float32([points_a[m.queryIdx].pt for m in good])
xy_b = np.float32([points_b[m.trainIdx].pt for m in good])
cv2.setRNGSeed(1)
H, ok = cv2.findHomography(xy_a, xy_b, cv2.RANSAC, 4)
print("RANSAC keeps:", int(ok.sum()))

if __name__ == "__main__":
    d = [(m.distance, n.distance) for m, n in pairs[:6]]
    print("distances of the first six:", [(int(x), int(y)) for x, y in d])
    shown = cv2.drawMatches(a, points_a, b, points_b, good, None, matchColor=(63, 210, 255),
                            matchesMask=ok.ravel().tolist(), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(DATA / "matches_street.jpg"), shown)
    print("saved data/matches_street.jpg")
