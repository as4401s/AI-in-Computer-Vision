"""worked_examples.py : every small number that video 36 calculates by hand, and a very small marching cubes in 2D.

What it needs:   numpy
What to expect:  the same numbers as in the video, in less than a second
"""
import numpy as np


def hit(centre, normal, direction):
    """Where does a ray from the camera hit a flat coin? The answer is the depth."""
    return centre @ normal / (direction @ normal)


def crossing(a, b):
    """Between two corners, the number changes from a to b. How far along the edge is the zero?"""
    return a / (a - b)


def marching_squares(field):
    """Marching cubes in 2D: in every square with a change of sign, one or two short lines. Returns the lines."""
    lines = []
    for y in range(field.shape[0] - 1):
        for x in range(field.shape[1] - 1):
            corners = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
            points = []
            for (x0, y0), (x1, y1) in zip(corners, corners[1:] + corners[:1]):
                a, b = field[y0, x0], field[y1, x1]
                if (a > 0) != (b > 0):                                   # one corner is outside, the other one inside
                    f = crossing(a, b)
                    points.append((x0 + f * (x1 - x0), y0 + f * (y1 - y0)))
            lines += [points[i:i + 2] for i in range(0, len(points), 2)]
    return lines


if __name__ == "__main__":
    print("1. A flat coin, 3 metres away, tilted by 45 degrees. We look 0.1 to the right for every metre")
    tilted = np.array([1, 0, 1]) / np.sqrt(2)
    print("   depth in the middle: %.2f m" % hit(np.array([0, 0, 3.]), tilted, np.array([0, 0, 1.])))
    print("   depth of this ray:   3 / 1.1 = %.2f m" % hit(np.array([0, 0, 3.]), tilted, np.array([.1, 0, 1.])))

    print("2. Two normals must agree: 1 - (coin . depth)")
    up = np.array([0., 1.])
    for degrees in (0, 60, 90):
        coin = np.array([np.sin(np.radians(degrees)), np.cos(np.radians(degrees))])
        print("   coin tilted by %2d degrees: mistake %.1f" % (degrees, 1 - coin @ up))

    print("3. TSDF: every depth picture says how far the surface is. We take the mean")
    print("   (2 + 0 + 1) / 3 = %+.0f centimetre" % np.mean([2, 0, 1]))

    print("4. Marching cubes: where is the zero on an edge?")
    print("   from +1 to -3: after %.2f of the way" % crossing(1, -3))
    print("   from +2 to -2: after %.2f of the way" % crossing(2, -2))
    y, x = np.mgrid[:9, :9] - 4.
    lines = marching_squares(np.hypot(x, y) - 3)                         # the distance to a circle with radius 3
    far = [np.hypot(p[0] - 4, p[1] - 4) for line in lines for p in line]
    print("   a circle with radius 3 on a grid of 9 x 9: %d short lines, radius %.2f to %.2f" % (len(lines), min(far), max(far)))

    print("5. Albedo times light")
    print("   white cup in weak light:  0.8 x 0.5 = %.1f" % (.8 * .5))
    print("   grey cup in bright light: 0.4 x 1.0 = %.1f" % (.4 * 1.0))
