"""The rules of SAM 3 for a film, rebuilt with two small networks: a finder, a follower, and a bookkeeper.

What it needs:   the same as highlighter.py, and the clip of a wet street
What to expect:  every car gets a number. The finder is wrong sometimes, so the bookkeeper keeps a score for every number:
                 plus one if the finder sees the thing again, minus one if not. About ten minutes on two processor cores

In every picture, SAM 3 does three things (Carion and others, 2025, section 3 and appendix C.3):
1. the follower moves all known masks to the new picture,   2. the finder looks for things that fit to the word,
3. the bookkeeper compares both: a pair is the same thing, a box without a mask is a new thing.
"""
import sys

import numpy as np

from clips import DATA, frames
from highlighter import Highlighter


def around(mask):
    """The box around a mask."""
    y, x = np.where(mask)
    return [x.min(), y.min(), x.max(), y.max()] if len(x) else [0, 0, 0, 0]


def overlap(a, b):
    """Intersection over union of two boxes."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    return both / max(area(a) + area(b) - both, 1)


def compare(masks, boxes, same=.4):
    """Which box belongs to which mask? Gives back the pairs, and the boxes that are left over."""
    pairs, new = {}, []
    for i, box in enumerate(boxes):
        fits = {n: overlap(around(m), box) for n, m in masks.items() if n not in pairs}
        best = max(fits, key=fits.get, default=None)
        if best is not None and fits[best] > same:
            pairs[best] = i                                        # a known thing
        elif all(overlap(around(m), box) < same for m in masks.values()):
            new.append(i)                                          # nobody follows this one: a new thing
    return pairs, new


class Bookkeeper:
    """Plus one for every look with a partner, minus one for every look without."""

    def __init__(self, wait=4):
        self.points, self.looks, self.wait, self.gone = {}, {}, wait, set()

    def look(self, known, pairs, new):
        for n in known:
            self.points[n] = self.points.get(n, 0) + (1 if n in pairs else -1)
            self.looks[n] = self.looks.get(n, 0) + 1
            if self.looks[n] == self.wait and self.points[n] < 0:  # the first looks are over: was it a mistake?
                self.gone.add(n)
        for n in new:
            self.points[n], self.looks[n] = 1, 1

    def shown(self, n):
        """A thing is on the screen if it has passed the first looks, and its points are not below zero."""
        return n not in self.gone and self.looks[n] >= self.wait and self.points[n] >= 0


def run(film, words, every=2):
    """Picture after picture: follow, find, compare."""
    pen, book, history = Highlighter(film), Bookkeeper(), []
    for i in range(len(film)):
        masks, there = {}, {}
        if pen.names:
            out = pen.model(inference_session=pen.memory, frame_idx=i)
            there = dict(zip(pen.memory.obj_ids, out.object_score_logits.flatten().tolist()))
            masks = {n: m for n, m in pen.masks(out).items() if there[n] > 0 and n not in book.gone}
        line = ""
        if i % every == 0:
            boxes, sure = pen.find(words, i)
            pairs, left = compare(masks, boxes)
            seen = [n for n in pen.names if there.get(n, 0) > 0 and n not in book.gone]         # hidden things do not count
            numbers = list(range(len(pen.names) + 1, len(pen.names) + 1 + len(left)))
            book.look(seen, pairs, numbers)
            if left:
                pen.names.update({n: words for n in numbers})
                pen.processor.add_inputs_to_inference_session(pen.memory, frame_idx=i, obj_ids=numbers,
                                                              input_boxes=[[boxes[k] for k in left]])
                masks = {n: m for n, m in pen.look(i).items() if n in numbers or n in masks}
            line = f"   {len(boxes)} boxes, {len(pairs)} known, {len(left)} new   points {book.points}"
        history.append((masks, there, dict(book.points), {n: book.shown(n) for n in book.points}, set(book.gone)))
        print(f"{i / 5:4.1f} s   {len(masks)} masks{line}", flush=True)
    return pen, book, history


if __name__ == "__main__":
    film = frames("street", 6, 15, 5)
    pen, book, history = run(film, sys.argv[1] if len(sys.argv) > 1 else "a car.")
    print("points at the end:", book.points, "  thrown away:", sorted(book.gone))
    numbers = list(pen.names)
    empty = np.zeros(film[0].shape[:2], bool)
    np.savez_compressed(DATA / "results/street.npz", numbers=numbers,
                        masks=np.packbits(np.array([[h[0].get(n, empty) for n in numbers] for h in history]), axis=-1),
                        scores=np.array([[h[1].get(n, 0) for n in numbers] for h in history]),
                        points=np.array([[h[2].get(n, 0) for n in numbers] for h in history]),
                        shown=np.array([[h[3].get(n, False) for n in numbers] for h in history]),
                        gone=np.array([[n in h[4] for n in numbers] for h in history]))
