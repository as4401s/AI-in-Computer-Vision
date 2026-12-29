"""worked_examples.py : every small number that video 35 calculates by hand.

What it needs:   numpy
What to expect:  the same numbers as in the video, in less than a second
"""
import numpy as np


def warp(places, weights, turns, steps):
    """Every blob mixes a few shared motions: six numbers per turn, three numbers per step."""
    w = weights / weights.sum(1, keepdims=True)
    a, b = np.split(w @ turns, 2, axis=1)                          # mix the turns
    a = a / np.linalg.norm(a, axis=1, keepdims=True)               # make a real turn
    b = b - (a * b).sum(1, keepdims=True) * a
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    R = np.stack([a, b, np.cross(a, b)], axis=2)                   # one 3 x 3 table per blob
    return np.einsum("nij,nj->ni", R, places) + w @ steps          # turn, and move


if __name__ == "__main__":
    print("1. One scene for every moment?")
    print("   10 seconds x 30 pictures x 100 megabytes = %d gigabytes" % (10 * 30 * 100 / 1000))

    print("2. Canonical space: the basic pose plus the change")
    print("   hand: ", np.round(np.array([1.0, 1.2]) + [0.3, -0.4], 2))
    print("   pause and try:", np.array([2, 1]) + [-0.5, 1.0])

    print("3. A memory for places and times")
    print("   one table with four directions: 64 x 64 x 64 x 64 = {:,} cells".format(64 ** 4))
    print("   six flat sheets: 6 x 64 x 64 = {:,} cells".format(6 * 64 ** 2))
    sheets = np.array([1.0, 0.5, 2.0, 1.0, 0.8, 1.0])
    print("   one blob asks six sheets, and multiplies: %.1f" % sheets.prod())
    sheets[4] = 0
    print("   if one sheet says zero: %.1f" % sheets.prod())

    print("4. A few shared motions. How much do we save?")
    all_free = 40_000 * 300 * 6
    shared = 10 * 300 * 6 + 40_000 * 10
    print("   every blob alone: {:,} numbers".format(all_free))
    print("   ten motions: {:,} + {:,} = {:,} numbers, {:.0f} times less".format(10 * 300 * 6, 40_000 * 10, shared, all_free / shared))

    print("5. Mix two motions: stand still, and turn by 90 degrees")
    turns = np.array([[1., 0, 0, 0, 1, 0],                          # stand still: x stays x, y stays y
                      [0., 1, 0, -1, 0, 0]])                        # turn by 90 degrees: x becomes y, y becomes -x
    steps = np.zeros((2, 3))
    places = np.array([[2., 0, 0], [1., 0, 0], [1., 0, 0]])         # forearm, elbow, table
    weights = np.array([[0., 1], [.5, .5], [.8, .2]])
    for name, p in zip(("forearm", "elbow", "weights 0.8 and 0.2"), warp(places, weights, turns, steps)):
        print("   %-20s %s   turned by %2.0f degrees" % (name, np.round(p[:2], 2) + 0., np.degrees(np.arctan2(p[1], p[0]))))
