"""A beating heart: how much does the muscle pull together?

What it needs:   torch, opencv-python, dm-tree, einshape; the MRI film (Zhang and others, 2010, CC BY 2.0)
What to expect:  24 points on the inner side of the muscle of the left chamber. BootsTAPIR follows them,
                 and we calculate the area inside of the ring in every picture.
                 The network learned from everyday films, so in this film it is often not sure ("can be seen" is low).
                 This shows how the method works. It is not a medical measurement
"""
import cv2
import numpy as np

from clips import DATA, frames
from point_model import Points

MIDDLE, FAR = np.array([236., 230.]), 56                              # the left chamber in the first picture, in pixels


def inner_edge(grey, angles):
    """From the middle outwards: where does the bright blood end, and the dark muscle begin?"""
    out = []
    for a in angles:
        r = np.arange(12, FAR, .5)
        x, y = MIDDLE[0] + r * np.cos(a), MIDDLE[1] + r * np.sin(a)
        line = cv2.remap(grey, x.astype(np.float32)[None], y.astype(np.float32)[None], cv2.INTER_LINEAR)[0].astype(float)
        fall = np.array([line[max(0, i - 6):i].mean() - line[i:i + 6].mean() for i in range(1, len(r) - 5)])
        out.append(r[1 + fall.argmax()])
    out = np.array(out)
    smooth = np.median([np.roll(out, k) for k in range(-2, 3)], 0)                      # one wrong angle must not disturb
    return MIDDLE + (smooth - .5)[:, None] * np.c_[np.cos(angles), np.sin(angles)]      # right on the edge


if __name__ == "__main__":
    film = frames("heart")[::3]
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    inner = inner_edge(cv2.GaussianBlur(cv2.cvtColor(film[0], cv2.COLOR_BGR2GRAY), (0, 0), 1), angles)
    outer = MIDDLE + (inner - MIDDLE) * (1 + 13 / np.linalg.norm(inner - MIDDLE, axis=1))[:, None]
    points = np.r_[inner, outer]
    x, y, side = int(MIDDLE[0] - 100), int(MIDDLE[1] - 100), 200                        # we cut out the heart
    places, seen = Points()([p[y:y + side, x:x + side, ::-1] for p in film], np.c_[np.zeros(len(points)), points - [x, y]])
    places = places + [x, y]
    area = np.array([cv2.contourArea(places[:24, i].astype(np.float32)) for i in range(len(film))])
    area = np.convolve(np.pad(area, 1, mode="edge"), np.ones(3) / 3, "valid")
    np.savez_compressed(DATA / "results/heart_points.npz", places=places, seen=seen, area=area)
    low = [i for i in range(2, len(area) - 2) if area[i] == area[max(0, i - 6):i + 7].min()]
    high = [area[max(0, i - 14):i + 15].max() for i in low]
    print(f"{len(film)} pictures, {len(low)} beats, {100 * seen.mean():.0f} percent of the points can be seen")
    print("the area gets smaller, beat by beat: " + ", ".join(f"{100 * (1 - area[i] / h):.0f} percent" for i, h in zip(low, high)))
    print(f"in the middle: {100 * np.median([1 - area[i] / h for i, h in zip(low, high)]):.0f} percent")
