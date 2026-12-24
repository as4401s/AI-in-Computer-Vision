"""Turns a very quick film (1,000 pictures in a second) into the messages of an event camera.

What it does: every pixel remembers the brightness of its last message, and sends a new one when the logarithm has changed by C.
What it needs: numpy, opencv-python. Input: data/ball_1000fps.npz, a simulated ball that flies towards a drone.
What to expect: the number of events, the picture data/events_ball.png, and the list data/ball_events.npz.
"""
from pathlib import Path
import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
d = np.load(DATA / "ball_1000fps.npz")
film = np.concatenate([d["first"][None], d["change"]]).cumsum(0, dtype=np.uint8).astype(float)     # 500 pictures, 180 x 320

C = 0.2
memory = np.log(film[0] + 1)
events = []
for t, picture in enumerate(film):
    change = np.log(picture + 1) - memory
    for p in (1, -1):
        y, x = np.nonzero(p * change > C)
        events += [(a, b, t, p) for a, b in zip(x, y)]
        memory[y, x] += p * C
print(len(events), "events")

e = np.array(events)
print("in the first 100 ms:", (e[:, 2] < 100).sum(), " in the last 100 ms:", (e[:, 2] >= 400).sum())
now = e[(e[:, 2] >= 420) & (e[:, 2] < 425)]
picture = np.full((180, 320, 3), 30, np.uint8)
picture[now[:, 1], now[:, 0]] = np.where(now[:, 3:] > 0, [190, 245, 255], [255, 140, 50])
cv2.imwrite(str(DATA / "events_ball.png"), cv2.resize(picture, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
np.savez_compressed(DATA / "ball_events.npz", x=e[:, 0], y=e[:, 1], t=e[:, 2], p=e[:, 3])
