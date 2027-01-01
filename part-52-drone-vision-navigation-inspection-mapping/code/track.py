"""
Who drives here, when the camera moves, too?   (Video 52)

What it does:  follows cars from a drone that turns and shakes in the wind. First without thinking about the drone.
               Then we take out the drone's own movement before we compare two pictures.
What it needs: numpy. The boxes of the cars and the movement of the ground are in data/crossing.json.
Run:           python track.py
What you see:  12 cars get 22 numbers. Without the drone's movement: 14 numbers, and we see who waits.

How data/crossing.json was made: a real photo of a crossing (OpenDroneMap sample data, CC0), cars from the same photos,
and a simulated drone that moves, 6 pictures per second. The movement of the ground is measured with the function
`ground_movement` below: 400 corners, and the movement that most of them agree on (RANSAC).
"""
import json
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def ground_movement(before, now):
    """Two grey pictures -> how has the ground moved? (needs OpenCV). Most corners belong to the ground, not to the cars."""
    import cv2
    corners = cv2.goodFeaturesToTrack(before, 400, .01, 12)
    there, found, _ = cv2.calcOpticalFlowPyrLK(before, now, corners, None, winSize=(21, 21), maxLevel=4)
    ok = found[:, 0] > 0
    move, _ = cv2.estimateAffinePartial2D(corners[ok], there[ok], ransacReprojThreshold=2.)
    return np.r_[move, [[0, 0, 1]]]


def follow(data, take_out_the_drone):
    """A simple tracker: every car is expected where it was going, and the closest box belongs to it."""
    tracks, next_number, answer = [], 1, []
    for f, cars in enumerate(data["cars"]):
        H = np.array(data["ground"][f]) if take_out_the_drone else np.eye(3)
        boxes = np.array([c[1:] for c in cars]).reshape(-1, 4)
        middle = (boxes[:, :2] + boxes[:, 2:]) / 2
        for t in tracks:                                    # 1. where do we expect every car now?
            t["v"] = H[:2, :2] @ t["v"]
            t["p"] = (H @ [*t["p"], 1])[:2] + t["v"]
        pairs = sorted((np.linalg.norm(t["p"] - middle[j]), i, j) for i, t in enumerate(tracks) for j in range(len(boxes)))
        belongs, used = {}, set()
        for far, i, j in pairs:                             # 2. the closest pairs first
            if far < 60 and i not in belongs and j not in used:
                belongs[i] = j; used.add(j)
        for i, t in enumerate(tracks):                      # 3. correct the place and the speed
            t["j"] = belongs.get(i)
            if t["j"] is None:
                t["missing"] += 1; continue
            r = middle[t["j"]] - t["p"]
            t["p"] = t["p"] + .75 * r
            t["v"] = t["v"] + (.35 if t["seen"] > 2 else .7) * r
            t["missing"] = 0; t["seen"] += 1
        tracks = [t for t in tracks if t["missing"] <= 6]   # 4. gone for a whole second: forget it
        for j in range(len(boxes)):
            if j not in used:                               # 5. a box that belongs to nobody: a new number
                tracks.append(dict(number=next_number, p=middle[j].copy(), v=np.zeros(2), missing=0, seen=1, j=j)); next_number += 1
        speed = data["frames_per_second"] / data["pixels_per_metre"][f]
        answer.append([(t["number"], int(cars[t["j"]][0]), np.linalg.norm(t["v"]) * speed) for t in tracks if t["j"] is not None])
    return answer, next_number - 1


if __name__ == "__main__":
    data = json.load(open(DATA + "/crossing.json"))
    for take_out in (False, True):
        answer, numbers = follow(data, take_out)
        print("the drone's movement taken out:" if take_out else "the simple tracker:", numbers, "numbers for",
              len({c[0] for cars in data["cars"] for c in cars}), "cars")
    speeds = {}
    for frame in answer[12:]:
        for _, car, v in frame:
            speeds.setdefault(car, []).append(v)
    for car, v in sorted(speeds.items()):
        v = np.median(v)
        print(f"  car {car:2d}:", "waits" if v < 1 else f"{v * 3.6:.0f} km/h")
