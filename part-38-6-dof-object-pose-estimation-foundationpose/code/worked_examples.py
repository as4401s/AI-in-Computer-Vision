"""worked_examples.py : every small number that video 38 calculates by hand.

What it needs:   numpy
What to expect:  the same numbers as in the video, in less than a second
"""
import numpy as np


def turn(degrees):
    """A rotation around the upright axis, seen from above."""
    a = np.deg2rad(degrees)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def six_to_matrix(first, second):
    """Two arrows become a clean rotation."""
    x = first / np.linalg.norm(first)                  # make the first arrow 1 long
    y = second - (x @ second) * x                      # take away what points in the same direction
    y = y / np.linalg.norm(y)                          # make it 1 long, too
    z = np.cross(x, y)                                 # the third arrow stands on both
    return np.stack([x, y, z], axis=1)


def add(points, R, t, R0, t0):
    """The mean distance of every point from its true place."""
    ours, true = points @ R.T + t, points @ R0.T + t0
    return np.linalg.norm(ours - true, axis=1).mean()


def add_s(points, R, t, R0, t0):
    """The mean distance of every point from the nearest true point."""
    ours, true = points @ R.T + t, points @ R0.T + t0
    far = np.linalg.norm(ours[:, None] - true[None], axis=2)      # all distances
    return far.min(axis=1).mean()                                 # only the nearest one


if __name__ == "__main__":
    show = lambda a: str((np.round(a, 1) + 0.).tolist())
    print("1. Turn, then move: x_camera = R x + t (in centimetres, seen from above)")
    handle = np.array([6, 0, 0.])
    R, t = turn(90), np.array([20, 10, 0.])
    print("   the handle:                 ", show(handle))
    print("   after a quarter turn:       ", show(R @ handle))
    print("   after the move:             ", show(R @ handle + t))
    print("   pause and try, half a turn, then (10, 5):", show(turn(180) @ handle + [10, 5, 0]))
    print("2. Six numbers become a rotation")
    R6 = six_to_matrix(np.array([3, 0, 0.]), np.array([2, 5, 0.]))
    print("   (3, 0, 0) and (2, 5, 0) ->", show(R6.T), "  volume (1 = no mirror, nothing stretched):", round(float(np.linalg.det(R6)), 6))
    print("3. How many guesses?")
    print("   42 directions x 12 turns of the picture =", 42 * 12)
    print("4. ADD and ADD-S: a square coaster, 10 cm x 10 cm, turned by a quarter")
    corners = np.array([[5, 5, 0], [-5, 5, 0], [-5, -5, 0], [5, -5, 0.]])
    zero = np.zeros(3)
    print("   ADD   =", round(float(add(corners, turn(90), zero, np.eye(3), zero)), 6), "cm")
    print("   ADD-S =", round(float(add_s(corners, turn(90), zero, np.eye(3), zero)), 6), "cm")
    print("5. Right or wrong? A tenth of the size of the mug")
    print("   12.5 cm / 10 =", 12.5 / 10, "cm")
