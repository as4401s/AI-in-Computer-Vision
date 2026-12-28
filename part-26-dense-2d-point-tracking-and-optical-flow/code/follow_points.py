"""The silver car drives behind a woman. Do the points on the car survive?

What it needs:   torch, torchvision, opencv-python, dm-tree, einshape; the street film
What to expect:  48 points on the car, two ways: BootsTAPIR with all pictures together, and RAFT from picture to picture.
                 How many points are still on the car after the woman? The film with the points is data/results/points.mp4
"""
import cv2
import numpy as np

from clips import DATA, frames
from drift_test import chain
from point_model import Points
from raft_flow import Raft

START, END = 9., 15.                                     # seconds of the film
CUT = np.array([320, 77, 613])                           # we cut out a square: left, top, side
CAR = np.array([[604, 434], [610, 378], [657, 325], [707, 291], [881, 294], [903, 347], [916, 391], [908, 448], [757, 463], [626, 444]])  # its outline in the first picture


def on_the_car(picture, how_many=48):
    """Corners on the car, with some space between them."""
    mask = np.zeros(picture.shape[:2], np.uint8)
    cv2.fillPoly(mask, [CAR], 255)
    return cv2.goodFeaturesToTrack(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), how_many, .01, 14, mask=mask)[:, 0]


if __name__ == "__main__":
    x, y, side = CUT
    film = frames("street", START, END, 10)
    first = on_the_car(film[0])
    start = np.c_[np.zeros(len(first)), first - CUT[:2]]
    cuts = [p[y:y + side, x:x + side, ::-1] for p in film]
    tap = Points()
    places, seen = tap(cuts, start)

    raft, fine = Raft(), [cv2.resize(p[y:y + side, x:x + side], (512, 512)) for p in frames("street", START, END, 30)]

    def arrows(old, new, now):
        a = cv2.remap(raft(old, new), now[:, 0].astype(np.float32)[None], now[:, 1].astype(np.float32)[None], cv2.INTER_LINEAR)[0]
        return np.clip(now + a, 0, 511)

    k = 512 / side
    slid = chain(fine, start * [1, k, k], arrows)[:, ::3] / k
    np.savez_compressed(DATA / "results/street_points.npz", tap=places + CUT[:2], seen=seen, raft=slid + CUT[:2])
    middle = np.median(places[:, -1][seen[:, -1]], 0) if seen[:, -1].any() else np.full(2, np.nan)
    print(f"{len(first)} points on the car, {len(film)} pictures in {END - START:.0f} seconds")
    for i in range(0, len(film), 5):
        gone = np.linalg.norm(slid[:, i] - places[:, i], axis=1)
        print(f"   {i / 10:.1f} s: BootsTAPIR sees {seen[:, i].sum():2d} points; RAFT and BootsTAPIR agree (10 pixels) on {(gone < 10).sum():2d}")
    out = cv2.VideoWriter(str(DATA / "results/points.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (side, side))
    for i, p in enumerate(cuts):
        p = p[..., ::-1].copy()
        for q in range(len(first)):
            cv2.circle(p, places[q, i].astype(int).tolist(), 4, (80, 220, 90), -1 if seen[q, i] else 1)
            cv2.circle(p, slid[q, i].astype(int).tolist(), 2, (80, 80, 255), -1)
        out.write(p)
    out.release()
