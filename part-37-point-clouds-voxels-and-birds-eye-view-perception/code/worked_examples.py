"""worked_examples.py : every small number that video 37 calculates by hand.

What it needs:   numpy
What to expect:  the same numbers as in the video, in less than a second
"""
import itertools

import numpy as np


def z_number(x, y, bits=3):
    """The bits of y and x take turns: y2 x2 y1 x1 y0 x0."""
    return sum(((x >> b) & 1) << (2 * b) | ((y >> b) & 1) << (2 * b + 1) for b in range(bits))


def cell_of(x, y, half=50., cell=.5):
    """The column and the row of a place on the map."""
    return int((x + half) // cell), int((y + half) // cell)


if __name__ == "__main__":
    print("1. The order of the points must not matter")
    table = np.array([[1, 5, 2], [4, 0, 3], [2, 2, 6]])
    answers = {tuple(int(v) for v in table[list(p)].max(0)) for p in itertools.permutations(range(3))}
    print("   three points with three numbers each, in all 6 orders. The largest numbers are always", answers)

    print("2. How many voxels?")
    print(f"   100 m x 100 m x 5 m in boxes of 10 cm: 1000 x 1000 x 50 = {1000 * 1000 * 50:,}")

    print("3. The number of a cell on the line (Z-order)")
    print(f"   x = 2 = {2:02b}, y = 3 = {3:02b}: the bits take turns -> {z_number(2, 3, 2):04b} = {z_number(2, 3, 2)}")
    print(f"   x = 3 = {3:02b}, y = 1 = {1:02b}: the bits take turns -> {z_number(3, 1, 2):04b} = {z_number(3, 1, 2)}")
    print("   a map of 4 x 4 cells:")
    for y in (3, 2, 1, 0):
        print("     ", " ".join(f"{z_number(x, y):2d}" for x in range(4)))

    print("4. Lift: the features go to every distance, as strong as the probability there")
    alpha, feature = np.array([.1, .7, .2]), np.array([10, 4])
    print("   probabilities for 10, 11 and 12 metres:", alpha, "  feature:", feature)
    print("   ", np.round(np.outer(alpha, feature), 1).tolist())

    print("5. Splat: in which cell of the map is this place? 100 m x 100 m, cells of half a metre: 200 x 200")
    print("   12.3 m to the right:  (12.3 + 50) / 0.5 = %.1f -> column %d" % ((12.3 + 50) / .5, cell_of(12.3, 0)[0]))
    print("   20 m to the front:    (20 + 50) / 0.5 = %.0f   -> row %d" % ((20 + 50) / .5, cell_of(0, 20)[1]))
    print("   10 m to the left:     (-10 + 50) / 0.5 = %.0f  -> column %d" % ((-10 + 50) / .5, cell_of(-10, 0)[0]))

    print("6. How good is the map? The common area divided by the whole area (IoU)")
    print("   30 cells are in both, 20 only in our map, 10 only in the truth: 30 / 60 =", 30 / 60)

    print("7. A camera that is turned by a small angle")
    for degrees in (1, 2):
        print("   %d degrees, at 40 metres: 40 x tan(%d) = %.1f m" % (degrees, degrees, 40 * np.tan(np.radians(degrees))))
