"""ByteTrack and BoT-SORT on real films, with our own tracker.

What it needs:   detect.py was run before
What to expect:  how many numbers each tracker gives out, and how much time it needs for one picture.
                 The films with boxes and numbers are in data/results
"""
import sys
import time

import cv2
import numpy as np

from camera_motion import camera_motion
from clips import DATA, frames
from detect import JOBS
from looks import Looks
from tracker import Tracker, corners

COLOURS = [(63, 210, 255), (160, 224, 92), (255, 213, 52), (255, 137, 176), (107, 107, 255), (90, 160, 255), (240, 160, 200)]
LEVEL = {"street": (.6, .1, .7), "drone": (.6, .1, .7),                     # sure, unsure, and enough for a new track
         "belt": (.4, .1, .45), "highway": (.3, .1, .35)}                   # the detector that reads gives lower scores here
KINDS = {"only the sure boxes": dict(two_stages=False), "ByteTrack": {}, "with the camera": {}, "BoT-SORT": {}}


def follow(name, kind, film, rows):
    """Gives back, for every picture, the list of the tracker, and the time in milliseconds without the detector."""
    tracker, out, clock, old = Tracker(sure=LEVEL[name][0], unsure=LEVEL[name][1], new=LEVEL[name][2], **KINDS[kind]), [], [], None
    see = Looks() if kind == "BoT-SORT" else None
    for i, picture in enumerate(film):
        now = rows[rows[:, 0] == i]
        boxes, scores, move = now[:, 1:5], now[:, 5], None
        start = time.perf_counter()
        if kind in ("with the camera", "BoT-SORT"):
            grey = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
            move = None if old is None else camera_motion(old, grey, boxes)[0]
            old = grey
        look = see(picture, boxes) if see else None
        out.append(tracker.step(boxes, scores, move, look))
        clock.append(1000 * (time.perf_counter() - start))
    return out, np.median(clock)


def paint(picture, tracks):
    """Boxes with numbers. A dashed box means: here, an unsure box has helped."""
    out = picture.copy()
    for number, box, weak in tracks:
        x0, y0, x1, y1 = corners(box)[0].astype(int)
        colour = COLOURS[number % len(COLOURS)]
        cv2.rectangle(out, (x0, y0), (x1, y1), colour, 1 if weak else 3)
        cv2.putText(out, str(number), (x0, y0 - 8), cv2.FONT_HERSHEY_SIMPLEX, .9, colour, 3)
    return out


if __name__ == "__main__":
    for name in sys.argv[1:] or JOBS:
        film, rows = frames(name, *JOBS[name][:3]), np.load(DATA / f"results/{name}.npz")["rows"]
        for kind in KINDS:
            out, ms = follow(name, kind, film, rows)
            numbers = [n for p in out for n, _, _ in p]
            long = sum(numbers.count(n) >= JOBS[name][2] / 2 for n in set(numbers))
            print(f"{name:8s} {kind:20s} {len(set(numbers)):3d} numbers, {long:3d} for half a second or more, {ms:6.1f} ms per picture",
                  flush=True)
            np.savez_compressed(DATA / f"results/{name}_{list(KINDS).index(kind)}.npz",
                                tracks=np.array([[i, n, *b, w] for i, p in enumerate(out) for n, b, w in p]))
            film_out = cv2.VideoWriter(str(DATA / f"results/{name}_{list(KINDS).index(kind)}.mp4"),
                                       cv2.VideoWriter_fourcc(*"mp4v"), JOBS[name][2], film[0].shape[1::-1])
            for picture, tracks in zip(film, out):
                film_out.write(paint(picture, tracks))
            film_out.release()
