"""viewer.py : a small viewer for points in 3D. Turn the village with the mouse.

What it needs:   numpy, opencv-python, a computer with a screen, and the file of one_pass.py
Keys:            drag = turn, + and - = nearer and farther, s = save a picture, q = close

  python viewer.py                 # data/out/village.ply
  python viewer.py my_points.ply
"""
import sys
from pathlib import Path

import cv2
import numpy as np

SIZE = (1280, 720)


def load_ply(path):
    """Reads the points and the colours that one_pass.py has written."""
    head, body = Path(path).read_bytes().split(b"end_header\n", 1)
    count = int(head.split(b"element vertex ")[1].split()[0])
    rows = np.frombuffer(body, dtype=[("p", "<f4", 3), ("c", "u1", 3)], count=count)
    return rows["p"].astype(float), rows["c"]


def draw(points, colours, turn, tilt, far):
    """One picture. Every point is turned, moved away, and divided by its depth. Far points first."""
    a, b = np.radians(turn), np.radians(tilt)
    around = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    down = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    x, y, z = (points @ around.T @ down.T).T
    depth = far - z
    u, v = SIZE[0] / 2 + 900 * x / depth, SIZE[1] / 2 - 900 * y / depth
    seen = (depth > .05) & (u >= 0) & (u < SIZE[0] - 2) & (v >= 0) & (v < SIZE[1] - 2)
    order = np.argsort(-depth[seen])
    u, v, c = u[seen][order].astype(int), v[seen][order].astype(int), colours[seen][order][:, ::-1]
    picture = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    for dx in (0, 1):
        for dy in (0, 1):
            picture[v + dy, u + dx] = c
    return picture


if __name__ == "__main__":
    file = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "data/out/village.ply"
    points, colours = load_ply(file)
    points = points - np.median(points, axis=0)
    state = dict(turn=0., tilt=20., far=3 * np.median(np.linalg.norm(points, axis=1)), last=None)

    def mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["last"] = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON and state["last"]:
            state["turn"] += .3 * (x - state["last"][0])
            state["tilt"] = np.clip(state["tilt"] + .3 * (y - state["last"][1]), -89, 89)
            state["last"] = (x, y)

    cv2.namedWindow("points")
    cv2.setMouseCallback("points", mouse)
    while True:
        picture = draw(points, colours, state["turn"], state["tilt"], state["far"])
        cv2.imshow("points", picture)
        key = cv2.waitKey(15) & 255
        if key == ord("q"):
            break
        if key in (ord("+"), ord("=")):
            state["far"] *= .9
        if key == ord("-"):
            state["far"] *= 1.1
        if key == ord("s"):
            cv2.imwrite("view.png", picture)
