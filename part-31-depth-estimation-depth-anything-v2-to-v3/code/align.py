"""align.py : scale and shift. We turn the numbers of the network into metres.

The network gives numbers without a unit. We look for one scale s and one shift t,
so that  s * answer + t  fits to the disparity 1 / depth  of the laser.

  python align.py
"""
import numpy as np

from photos import NAMES, laser, photo


def scale_and_shift(answer, true_disparity):
    """The best s and t for all points together (least squares)."""
    table = np.stack([answer, np.ones_like(answer)], axis=1)
    (s, t), *_ = np.linalg.lstsq(table, true_disparity, rcond=None)
    return s, t


def to_metres(answer, depth):
    """Fit s and t where the laser has an answer, then turn disparity into depth."""
    known = depth > 0
    s, t = scale_and_shift(answer[known], 1 / depth[known])
    disparity = np.clip(s * answer + t, 1 / 100, None)
    return 1 / disparity, s, t


def errors(guess, depth):
    """AbsRel: the mean error in parts of the true depth. Delta one: how many points are within 25 %."""
    known = depth > 0
    g, d = guess[known], depth[known]
    return np.mean(np.abs(g - d) / d), np.mean(np.maximum(g / d, d / g) < 1.25)


if __name__ == "__main__":
    from depth_model import Depth

    net = Depth("relative")
    for name in NAMES:
        depth = laser(name)
        metres, s, t = to_metres(net(photo(name)), depth)
        absrel, delta = errors(metres, depth)
        print(f"{name:8s} scale {s:.4f}  shift {t:.3f}  mean error {100 * absrel:4.1f} %  within 25 %: {100 * delta:4.1f} %")
