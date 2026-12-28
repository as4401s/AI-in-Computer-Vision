"""How did the camera move? Points on the road and on the houses tell us (the first addition of BoT-SORT).

What it needs:   opencv-python, numpy
What to expect:  a function that compares two pictures and gives back a 2 x 3 matrix: turn, zoom and shift.
                 Run it on its own: we turn and shift a picture ourselves, and the function finds our numbers again

1. find corners in the old picture, but not on the things that we follow
2. look where these corners are in the new picture (optical flow, video 26)
3. RANSAC finds the one movement that fits most of the corners, and leaves out the others
"""
import cv2
import numpy as np


def camera_motion(old, new, boxes=()):
    """Two grey pictures go in. boxes = [x, y, width, height] of the things that move on their own."""
    mask = np.full(old.shape, 255, np.uint8)
    for x, y, w, h in np.asarray(boxes, float).reshape(-1, 4):
        mask[max(0, int(y - h / 2)):int(y + h / 2) + 1, max(0, int(x - w / 2)):int(x + w / 2) + 1] = 0
    corners = cv2.goodFeaturesToTrack(old, 600, .01, 10, mask=mask)
    if corners is None or len(corners) < 10:
        return np.eye(2, 3), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, bool)
    there, found, _ = cv2.calcOpticalFlowPyrLK(old, new, corners, None, winSize=(21, 21), maxLevel=4)
    a, b = corners[found[:, 0] == 1][:, 0], there[found[:, 0] == 1][:, 0]
    A, inside = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
    if A is None:
        return np.eye(2, 3), a, b, np.zeros(len(a), bool)
    return A, a, b, inside[:, 0].astype(bool)


if __name__ == "__main__":
    luck = np.random.default_rng(0)
    picture = cv2.GaussianBlur(cv2.resize(luck.integers(0, 255, (90, 160), np.uint8), (1280, 720)), (0, 0), 2)
    true = cv2.getRotationMatrix2D((640, 360), 1.5, 1.01) + np.array([[0, 0, 14.], [0, 0, -6.]])
    A, a, b, inside = camera_motion(picture, cv2.warpAffine(picture, true, (1280, 720)))
    print("our own movement:\n", true.round(3), "\nfound again:\n", A.round(3))
    print(f"{inside.sum()} of {len(a)} corners fit")
