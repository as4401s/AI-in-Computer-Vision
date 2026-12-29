"""zorder.py : one long line through all points. The idea behind Point Transformer V3 (Wu and others, 2024).

What it needs:   numpy, scipy, and the file data/street.npz of this folder
What to expect:  the time for two ways to find the neighbours of a point, and how near the neighbours on the line are
"""
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

DATA = Path(__file__).resolve().parents[1] / "data"


def z_number(points, cell=.1):
    """The bits of x, y and z take turns. Points with similar numbers are near each other in the street."""
    v = np.floor((points - points.min(0)) / cell).astype(np.uint64)
    number = np.zeros(len(v), np.uint64)
    for bit in range(16):
        for axis in range(3):
            number |= ((v[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
    return number


def pieces(points, size=1024):
    """Sort all points along the line, and cut the line into pieces. Every piece is one group for the attention."""
    order = np.argsort(z_number(points))
    return order[:len(order) // size * size].reshape(-1, size)


if __name__ == "__main__":
    street = np.load(DATA / "street.npz")
    points = (street["points"] / 100.).astype(np.float64)
    print(f"{len(points):,} points")

    def best(f, n=5):
        times = []
        for _ in range(n):
            t = time.perf_counter()
            f()
            times.append(time.perf_counter() - t)
        return min(times) * 1000

    search = best(lambda: cKDTree(points).query(points, k=16))
    line = best(lambda: pieces(points))
    print(f"search the 16 nearest neighbours of every point: {search:4.0f} ms")
    print(f"sort along the line, cut into pieces of 1,024:   {line:4.0f} ms   ({search / line:.0f} times faster)")
    groups = pieces(points)
    apart = np.linalg.norm(points[groups] - np.median(points[groups], axis=1, keepdims=True), axis=2)
    rng = np.random.default_rng(0)
    mixed = points[rng.permutation(len(points))[:groups.size].reshape(groups.shape)]
    print(f"{len(groups)} pieces. Half of all points are nearer than {np.median(apart):.1f} m to the middle of their piece")
    print(f"without sorting: {np.median(np.linalg.norm(mixed - np.median(mixed, axis=1, keepdims=True), axis=2)):.1f} m")
