"""Find one product in a messy picture, and look at it from the front.

What it does : knows one flat photo of a cookie box, finds the box in a cluttered scene with ORB and RANSAC, draws its
               outline, and straightens it. In the same way a phone straightens the photo of a paper form
What it needs: numpy and opencv-python
What to expect: about fifty pairs, most of them agree, and the outline fits the box
Run          : python code/find_box.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
box = cv2.imread(str(DATA / "box.png"))
scene = cv2.imread(str(DATA / "box_in_scene.png"))

# --- 1. Keypoints, descriptors, ratio test: the same three steps as with the photos of the street ----------------------------
orb = cv2.ORB_create(2000)
kb, db = orb.detectAndCompute(box, None)
ks, ds = orb.detectAndCompute(scene, None)
good = [m for m, n in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(db, ds, k=2) if m.distance < 0.75 * n.distance]
cv2.setRNGSeed(1)
H, ok = cv2.findHomography(np.float32([kb[m.queryIdx].pt for m in good]),
                           np.float32([ks[m.trainIdx].pt for m in good]), cv2.RANSAC, 4)
print("pairs:", len(good), " agree:", int(ok.sum()))

# --- 2. Where are the four corners of the box in the scene? -----------------------------------------------------------------------
h, w = box.shape[:2]
corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
outline = cv2.perspectiveTransform(corners, H)
print("outline:", outline.reshape(-1, 2).round().astype(int).tolist())

# --- 3. The way back: bend the scene, so that the box lies flat in front of us ----------------------------------------------------
straight = cv2.warpPerspective(scene, np.linalg.inv(H), (w, h))
cv2.imwrite(str(DATA / "box_straight.png"), straight)
cv2.polylines(scene, [outline.astype(np.int32)], True, (160, 224, 92), 4, cv2.LINE_AA)
cv2.imwrite(str(DATA / "box_found.png"), scene)
print("saved data/box_found.png and data/box_straight.png")
