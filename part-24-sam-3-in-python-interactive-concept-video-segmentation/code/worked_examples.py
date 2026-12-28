"""Every small number that video 24 calculates by hand. It needs only NumPy.

What to expect:  ten short examples, printed step by step
"""
import numpy as np


def title(n, text):
    print(f"\n{n}. {text}")


if __name__ == "__main__":
    title(1, "Is the word there at all? The score of SAM 3: presence x match")
    for word, there, match in (("forklift", .97, .92), ("bicycle", .03, .70)):
        print(f"   {word:9s} presence {there:.2f} x match {match:.2f} = {there * match:.2f}")

    title(2, "Where would you click? The deeper mistake wins")
    for missing, extra in ((25, 19), (12, 40)):
        best = "a plus in the missing part" if missing >= extra else "a minus in the extra part"
        print(f"   missing part: {missing} pixels deep, extra part: {extra} pixels deep -> {best}")

    title(3, "How far to the edge? A small mistake of 5 x 7 squares")
    part = np.array([[0, 1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1],
                     [0, 1, 1, 1, 1, 1, 0]])
    ring, left = np.zeros_like(part), np.pad(part, 1)
    while left.any():                                                    # peel off one ring of squares after the other
        ring += left[1:-1, 1:-1]
        a = left
        left = np.zeros_like(a)
        left[1:-1, 1:-1] = (a[1:-1, 1:-1] & a[:-2, 1:-1] & a[2:, 1:-1] & a[1:-1, :-2] & a[1:-1, 2:]
                            & a[:-2, :-2] & a[:-2, 2:] & a[2:, :-2] & a[2:, 2:])
    print("  ", str(ring).replace("\n", "\n   "))
    print("   the highest number is", ring.max(), ": click there")

    title(4, "Which box belongs to which mask? The overlap (IoU)")
    fits = np.array([[.86, .02, .00], [.03, .79, .00]])
    for i, row in enumerate(fits):
        print(f"   mask {i + 1}: {row}   best box: {row.argmax() + 1} ({row.max():.2f})")
    print("   box 3 has no mask: a new thing, number 3")

    title(5, "The bookkeeper: plus one with a partner, minus one without")
    for name, hits in (("a real car", 13), ("a wrong box", 5), ("pause and try", 7)):
        print(f"   {name:13s} 16 pictures, {hits:2d} with a partner: {hits} - {16 - hits} = {hits - (16 - hits):+d}")

    title(6, "The waiting time: 15 pictures")
    print(f"   at 30 pictures per second: 15 / 30 = {15 / 30} seconds")

    title(7, "The notes of one thing: 7 pictures, 72 x 72 places, 64 numbers")
    one = 7 * 72 * 72 * 64
    print(f"   7 x 72 x 72 x 64 = {one:,} numbers")
    print(f"   20 things, each with its own notes: {20 * one:,}")

    title(8, "Buckets: 16 things share one pass")
    for things in (1, 16, 20, 40, 100):
        print(f"   {things:3d} things: {things:3d} passes alone, {int(np.ceil(things / 16))} with buckets")

    title(9, "What comes out of one bucket? 5 tokens for every place")
    print(f"   3 masks + 1 score + 1 'is it there?' = 5,  5 x 16 = {5 * 16} tokens")

    title(10, "How much time is there for a live film?")
    print(f"   30 pictures per second: 1000 / 30 = {1000 / 30:.0f} milliseconds for every picture")
