"""
At which height do all photos show the same?   (Video 52)

What it does:  takes one place on the ground (the middle of a small roof with six sides) and five drone photos.
               For every height we ask each photo: what would you show here? At the right height, all five agree.
               A whole map asks this question for almost one million places.
What it needs: numpy, opencv-python. The five pieces of photos are in data/five_photos/.
Run:           python height.py
What you see:  the height of the roof, about 2.9 metres, and a picture height.jpg

The photos: "Aukerman" sample data of OpenDroneMap (CC0). The places of the cameras come from structure from motion.
"""
import json
import os

import cv2
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "five_photos")
SIDE, PIXEL = 4.5, .0225            # we look at a square of 4.5 metres, one pixel is 2.25 centimetres


def what_would_you_show(photo, camera, height):
    """Put a flat sheet at this height, and look where every point of it is in the photo."""
    n = int(SIDE / PIXEL)
    a = (np.arange(n) + .5) * PIXEL - SIDE / 2
    x, y = np.meshgrid(a, -a)                                   # x to the east, y to the north
    points = np.stack([x, y, np.full_like(x, height), np.ones_like(x)], -1) @ np.array(camera).T
    u, v = points[..., 0] / points[..., 2], points[..., 1] / points[..., 2]
    return cv2.remap(photo, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)


def agree(pieces):
    """1 = all pictures are the same, 0 = they have nothing to do with each other."""
    grey = [cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.5) for p in pieces]
    grey = [(g - g.mean()) / (g.std() + 2) for g in grey]       # a bright photo and a dark photo can still agree
    return np.mean([(grey[i] * grey[j]).mean() for i in range(len(grey)) for j in range(i)])


if __name__ == "__main__":
    cameras = json.load(open(DATA + "/cameras.json"))
    photos = [cv2.imread(os.path.join(DATA, c["photo"])) for c in cameras]
    heights = np.arange(0, 5.01, .125)
    scores, rows = [], []
    for h in heights:
        pieces = [what_would_you_show(p, c["camera"], h) for p, c in zip(photos, cameras)]
        scores.append(agree(pieces))
        if h in (0, 1, 2, 3, 4):
            rows.append(np.hstack(pieces))
            print(f"{h:.0f} metres: they agree {scores[-1]:.2f}  " + "#" * int(60 * scores[-1]))
    print("best height:", round(float(heights[int(np.argmax(scores))]), 1), "metres")
    cv2.imwrite("height.jpg", np.vstack(rows))
