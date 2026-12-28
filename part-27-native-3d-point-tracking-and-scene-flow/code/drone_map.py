"""Ego-motion in a real film: a drone flies above a white car. Which way does the car drive?

What it needs:   opencv-python, numpy; clips.py, camera_motion.py and the tracks of part 25; the film of the drone (Pexels License)
What to expect:  in the picture, the car stays at nearly the same place. We take the movement of the drone out:
                 all pictures lie on one map (data/results/map.jpg), and there we see the way of the car.
                 The ground is nearly flat, so a turn, a zoom and a shift are enough here
"""
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
PART25 = next(HERE.parent.parent.glob("part-25*"))
sys.path.append(str(PART25 / "code"))
from camera_motion import camera_motion                                                  # noqa: E402
from clips import frames                                                                 # noqa: E402
from detect import JOBS                                                                  # noqa: E402

RESULTS = HERE.parent / "data/results"


def three(A):
    return np.r_[A, [[0, 0, 1]]]


if __name__ == "__main__":
    film = frames("drone", *JOBS["drone"][:3])
    tracks = np.load(PART25 / "data/results/drone_2.npz")["tracks"]                      # picture, number, x, y, width, height
    to_map, old = [np.eye(3)], cv2.cvtColor(film[0], cv2.COLOR_BGR2GRAY)
    for i, picture in enumerate(film[1:], 1):
        grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
        move = camera_motion(old, grey, tracks[tracks[:, 0] == i - 1][:, 2:6])[0]        # corners, but not on the cars
        to_map.append(to_map[-1] @ np.linalg.inv(three(move)))                           # picture i -> the map (= picture 0)
        old = grey
    to_map = np.array(to_map)

    car = tracks[tracks[:, 1] == 1]
    when = car[:, 0].astype(int)
    seen = car[:, 2:4]
    way = np.einsum("tij,tj->ti", to_map[when], np.c_[seen, np.ones(len(seen))])[:, :2]
    metre = np.median(car[:, 2:6][:, 3]) / 4.5                                           # a car is about 4.5 metres long
    size = lambda p: np.linalg.norm(p - p[0], axis=1).max()
    print(f"{len(film)} pictures, the white car is found in {len(when)} of them (in the others, a tree hides it)")
    print(f"in the picture, the car is never more than {size(seen):.0f} pixels away from its first place")
    length = np.linalg.norm(way[-1] - way[0])
    seconds = (when[-1] - when[0]) / JOBS["drone"][2]
    print(f"on the map, it drives {length:.0f} pixels: about {length / metre:.0f} metres in {seconds:.0f} seconds, "
          f"or {3.6 * length / metre / seconds:.0f} kilometres per hour")

    h, w = film[0].shape[:2]
    edges = np.concatenate([(M @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]]))[:2].T for M in to_map])
    low, high = edges.min(0), edges.max(0)
    shift = np.array([[1, 0, -low[0]], [0, 1, -low[1]], [0, 0, 1.]])
    size = tuple((np.ceil(high - low)).astype(int).tolist())
    paper = np.zeros((size[1], size[0], 3), np.uint8)
    for M, picture in zip(to_map, film):
        mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), shift @ M, size) > 250
        empty = mask & (paper.max(2) == 0)
        paper[empty] = cv2.warpPerspective(picture, shift @ M, size)[empty]
    cv2.imwrite(str(RESULTS / "map.jpg"), paper)
    np.savez_compressed(RESULTS / "drone_map.npz", to_map=to_map, shift=shift, seen=seen, way=way - low, when=when)
