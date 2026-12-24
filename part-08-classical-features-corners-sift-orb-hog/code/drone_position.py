"""A drone without GPS finds its place on a map.

What it does : has an aerial photo as a map. A simulated drone flies over it and takes 60 small pictures, turned, from
               another height, darker, and with noise. ORB and RANSAC find every picture on the map again
What it needs: numpy and opencv-python
What to expect: every picture is found, and the typical error is less than one metre
Run          : python code/drone_position.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
METRES = 0.6                                    # one pixel of the map is 60 centimetres on the ground
world = cv2.imread(str(DATA / "campus_from_above.jpg"))
rng = np.random.default_rng(0)

# --- 1. The map: keypoints and descriptors, calculated once before the flight ----------------------------------------------------
orb = cv2.ORB_create(12000)
map_points, map_desc = orb.detectAndCompute(world, None)
map_xy = np.float32([p.pt for p in map_points])
eye = cv2.ORB_create(1000)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def flight(k):
    """The true place, direction and height factor at the moment k (from 0 to 1): one large curve over the campus."""
    x = 300 + 1900 * k
    y = 660 + 330 * np.sin(2 * np.pi * k * 1.1)
    return x, y, 25 * np.sin(2 * np.pi * k * 1.7) + 20, 1.0 + 0.25 * np.sin(2 * np.pi * k)


def camera(k, w=480, h=360):
    """What the camera of the drone sees at the moment k."""
    x, y, angle, zoom = flight(k)
    M = cv2.getRotationMatrix2D((x, y), angle, zoom)
    M[:, 2] += (w / 2 - x, h / 2 - y)
    view = cv2.warpAffine(world, M, (w, h), flags=cv2.INTER_AREA).astype(np.float32)
    return np.clip(view * 0.7 + rng.normal(0, 8, view.shape), 0, 255).astype(np.uint8), (x, y)


def locate(view):
    """Match one camera picture with the map. Returns the place of its middle on the map, and the number of pairs."""
    points, desc = eye.detectAndCompute(view, None)
    good = [m for m, n in matcher.knnMatch(desc, map_desc, k=2) if m.distance < 0.8 * n.distance]
    if len(good) < 8:
        return None, len(good), 0
    H, ok = cv2.findHomography(np.float32([points[m.queryIdx].pt for m in good]),
                               map_xy[[m.trainIdx for m in good]], cv2.RANSAC, 5)
    if H is None:
        return None, len(good), 0
    h, w = view.shape[:2]
    return cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H)[0, 0], len(good), int(ok.sum())


if __name__ == "__main__":
    print("map:", round(world.shape[1] * METRES), "x", round(world.shape[0] * METRES), "metres,", len(map_points), "keypoints")
    cv2.setRNGSeed(1)
    errors, kept = [], []
    for i in range(60):
        view, true = camera(i / 59)
        place, pairs, agree = locate(view)
        errors.append(np.inf if place is None else METRES * float(np.hypot(place[0] - true[0], place[1] - true[1])))
        kept.append(agree)
        if i % 15 == 0:
            print(f"picture {i:2d}: {pairs} pairs, {agree} agree, error {errors[-1]:.2f} m")
    errors = np.array(errors)
    print(f"found within 5 metres: {int((errors < 5).sum())} of 60,  typical error {np.median(errors):.2f} m,"
          f"  largest {errors.max():.2f} m")
