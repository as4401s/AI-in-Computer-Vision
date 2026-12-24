"""From two photos to a small 3D model: the smallest example of structure from motion.

What it does : finds SIFT pairs in the two photos of the street, calculates how the second photographer moved, and then
               the place of every point in space
What it needs: numpy and opencv-python
What to expect: 869 pairs agree with one movement, and 867 of them lie in front of both cameras. We do not know the real
               lens, so the focal length of 620 pixels is a good guess: it is the one with the most pairs that agree.
               Two photos never tell the real size, so all distances are in steps of the photographer
Run          : python code/two_photos_3d.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
photos = [cv2.imread(str(DATA / f"leuven{c}.jpg")) for c in "AB"]
h, w = photos[0].shape[:2]

# --- 1. Find and compare many small SIFT keypoints. We look at the photos in double size ----------------------------------
sift = cv2.SIFT_create(12000, contrastThreshold=0.012, edgeThreshold=14)
grey = [cv2.resize(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC) for p in photos]
(k1, d1), (k2, d2) = [sift.detectAndCompute(g, None) for g in grey]
good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < 0.8 * n.distance]
p1 = np.float32([k1[m.queryIdx].pt for m in good]) / 2
p2 = np.float32([k2[m.trainIdx].pt for m in good]) / 2

# --- 2. How did the camera move? RANSAC looks for the movement that most pairs agree with ----------------------------------
focal = 620
K = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1.0]])
cv2.setRNGSeed(1)
E, agree = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.9999, threshold=1.0)
number, R, t, front = cv2.recoverPose(E, p1, p2, K, mask=agree.copy())
front = front.ravel() > 0
print("pairs after the ratio test:", len(good), " agree:", int(agree.sum()), " in front of both cameras:", number)
print("the camera turned by", round(float(np.degrees(np.arccos((np.trace(R) - 1) / 2))), 1), "degrees")

# --- 3. Where is every point in space? Two lines of sight meet in one place --------------------------------------------------
lines_1, lines_2 = K @ np.eye(3, 4), K @ np.hstack([R, t])
X = cv2.triangulatePoints(lines_1, lines_2, p1[front].T, p2[front].T)
X = (X[:3] / X[3]).T
near, middle, far = np.percentile(X[:, 2], (5, 50, 95))
print(f"distance of the points: near {near:.1f}, middle {middle:.1f}, far {far:.1f} steps")

if __name__ == "__main__":
    # --- 4. Save the points as a PLY file. Free viewers such as MeshLab or CloudCompare can open it -----------------------------
    colour = photos[0][p1[front][:, 1].astype(int), p1[front][:, 0].astype(int), ::-1]
    with open(DATA / "street.ply", "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(X)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (x, y, z), (r, g, b) in zip(X, colour):
            f.write(f"{x:.4f} {-y:.4f} {-z:.4f} {r} {g} {b}\n")
    print("saved data/street.ply")
