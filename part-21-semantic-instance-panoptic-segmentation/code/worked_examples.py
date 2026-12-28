"""Every small number that the video calculates by hand.

What it needs:   numpy
What to expect:  ten short examples, in the order of the video
"""
import numpy as np


def title(n, text):
    """Prints the headline of one example."""
    print(f"{n}. {text}")


if __name__ == "__main__":
    title(1, "One pixel, three names: the largest certainty wins")
    scores = np.array([2.0, 0.0, 1.0])
    e = np.exp(scores)
    for name, p in zip(("road", "car", "person"), e / e.sum()):
        print(f"   {name:8s}{p:.2f}")

    title(2, "IoU of two outlines: 40 pixels are shared, 10 only in the answer, 10 only in the truth")
    print(f"   {40} / ({40} + {10} + {10}) = {40 / 60:.2f}")

    title(3, "Max pooling forgets the place: two different squares, the same answer")
    a, b = np.array([[9, 1], [0, 2]]), np.array([[1, 2], [0, 9]])
    print(f"   largest of {a.ravel().tolist()} = {a.max()}   largest of {b.ravel().tolist()} = {b.max()}")

    title(4, "The short cut: 16 channels from below and 16 copied channels")
    print(f"   16 + 16 = {16 + 16} channels go into the next convolution")

    title(5, "Atrous convolution: the same nine weights, but further apart")
    for rate in (1, 6, 12, 18):
        print(f"   rate {rate:2d}: {2 * rate + 1:2d} x {2 * rate + 1:2d} pixels wide, 9 weights")
    x, w, rate, i = np.array([0, 1, 2, 3, 4, 5, 6]), np.array([1, 2, 1]), 2, 3
    parts = [w[k + 1] * x[i + rate * k] for k in (-1, 0, 1)]
    print(f"   seven numbers {x.tolist()}, weights {w.tolist()}, rate 2, in the middle: {' + '.join(map(str, parts))} = {sum(parts)}")

    title(6, "RoIAlign: the box of the man begins at pixel 788, one place of a coarse map is 32 pixels wide")
    print(f"   788 / 32 = {788 / 32:.1f}   rounded: {round(788 / 32)}   back in the photo: pixel {round(788 / 32) * 32}, {round(788 / 32) * 32 - 788} pixels too far")
    four, dx = np.array([10., 20.]), .25
    print(f"   between the places 10 and 20, one quarter of the way: {.75:.2f} x 10 + {dx:.2f} x 20 = {(1 - dx) * four[0] + dx * four[1]:.1f}")

    title(7, "A mask from a query: compare the query with two pixels")
    q = np.array([2., -1.])
    for name, p in (("pixel A", np.array([1.5, .5])), ("pixel B", np.array([.5, 2.]))):
        s = q @ p
        print(f"   {name}: 2 x {p[0]} - 1 x {p[1]} = {s:4.1f}   sigmoid {1 / (1 + np.exp(-s)):.2f}")

    title(8, "Masked attention: four places, and two of them are outside of the mask")
    s = np.array([2., 1., 2., 0.])
    for name, m in (("without the mask", [1, 1, 1, 1]), ("with the mask", [1, 1, 0, 0])):
        e = np.exp(np.where(np.array(m) > 0, s, -np.inf))
        print(f"   {name:18s}{(e / e.sum()).round(2)}")

    title(9, "Panoptic quality: three real people, three answers, two of them fit")
    ious, fp, fn = [.9, .7], 1, 1
    sq, rq = np.mean(ious), 2 / (2 + fp / 2 + fn / 2)
    print(f"   SQ = (0.9 + 0.7) / 2 = {sq:.2f}   RQ = 2 / (2 + 0.5 + 0.5) = {rq:.2f}   PQ = {sq * rq:.2f}")

    title(10, "Pause and try: four real cars, five answers, all four found with an overlap of 0.8")
    print(f"   SQ = 0.80   RQ = 4 / (4 + 0.5) = {4 / 4.5:.2f}   PQ = {.8 * 4 / 4.5:.2f}")
