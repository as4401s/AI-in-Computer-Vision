"""How many packages are on the belt? We put two answers together: the packages by their word, the belt by two clicks.

What it needs:   the results of one_click.py and words_to_masks.py, numpy, opencv-python
What to expect:  one line for every package: does it stand on the belt? And the two counts

The camera does not move, so one mask of the belt is enough for the whole film.
"""
import cv2
import numpy as np

from clips import DATA


def load(name):
    """The stored masks of one of the other scripts."""
    return np.unpackbits(np.load(DATA / f"results/{name}.npz")["masks"], axis=-1).astype(bool)


def stands_on(thing, ground):
    """The share of the pixels right below a thing that belong to the ground."""
    below = np.roll(thing, 12, axis=0) & ~thing              # push the mask 12 pixels down: what is new?
    return (below & ground).sum() / max(below.sum(), 1)


if __name__ == "__main__":
    belt, film = load("belt_plus")[0], load("parcels")       # film: picture, package, height, width
    belt = cv2.morphologyEx(belt.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)) > 0
    count = 0
    for number in range(film.shape[1]):
        seen = [i for i, picture in enumerate(film) if picture[number].any()]
        # a package can also hide the belt from us, so the other packages count as belt, too
        share = np.mean([stands_on(film[i, number], belt | film[i].any(0)) for i in seen])
        count += share > .5
        print(f"   package {number + 1}: in {len(seen):2d} pictures, {100 * share:3.0f} % of its lower edge"
              f"{'' if share > .5 else '   -> not on the belt'}")
    print(f"{film.shape[1]} packages in the film, {count} of them on the belt")
