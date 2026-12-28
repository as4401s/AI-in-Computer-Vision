"""ByteTrack from scratch, and the two additions of BoT-SORT: the motion of the camera, and the looks of a thing.

What it needs:   numpy, scipy, kalman.py
What to expect:  a class Tracker. Every picture: boxes and scores go in, boxes with numbers come out

The order in every picture (ByteTrack, 2022):
1. every track guesses its new place (Kalman filter)
2. the sure boxes are given to the tracks                      (first association)
3. the unsure boxes are given to the tracks that are left      (second association)
4. a sure box without a track begins a new track; an unsure box without a track is thrown away
5. a track without a box waits for 30 pictures, and then it ends

In the BoT-SORT paper, the overlap must be at least 0.5 before a look may count. We allow more: 0.1.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from kalman import Kalman


def corners(b):
    """[x, y, width, height] with the middle -> [left, top, right, bottom]"""
    b = np.atleast_2d(b)
    return np.c_[b[:, :2] - b[:, 2:4] / 2, b[:, :2] + b[:, 2:4] / 2]


def iou(a, b):
    """The overlap of every box in a with every box in b: intersection over union."""
    a, b = corners(a)[:, None], corners(b)[None]
    size = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None)
    both = size.prod(-1)
    return both / ((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - both)


def associate(cost, limit):
    """Who belongs to whom? The Hungarian algorithm finds the pairs with the smallest cost in total."""
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    rows, columns = linear_sum_assignment(cost)
    pairs = [(r, c) for r, c in zip(rows, columns) if cost[r, c] <= limit]
    return (pairs, [r for r in range(cost.shape[0]) if r not in {p[0] for p in pairs}],
            [c for c in range(cost.shape[1]) if c not in {p[1] for p in pairs}])


class Track:
    def __init__(self, number, box, look=None):
        self.number, self.filter, self.look, self.missed, self.seen = number, Kalman(box), look, 0, 1

    def guess(self):
        """One picture further. A hidden thing keeps its size."""
        if self.missed:
            self.filter.x[6:] = 0
        self.filter.predict()

    def give(self, box, look=None):
        """The track gets a box. Its look changes slowly: 90 percent old, 10 percent new."""
        self.filter.update(box)
        self.missed, self.seen = 0, self.seen + 1
        if look is not None:
            self.look = look if self.look is None else .9 * self.look + .1 * look
            self.look = self.look / np.linalg.norm(self.look)


class Tracker:
    def __init__(self, two_stages=True, sure=.6, unsure=.1, new=.7, wait=30):
        self.two_stages, self.sure, self.unsure, self.new, self.wait = two_stages, sure, unsure, new, wait
        self.tracks, self.count, self.time = [], 0, 0

    def cost(self, tracks, boxes, looks):
        """1 - overlap. With looks: a very similar look may beat the overlap (BoT-SORT)."""
        far = 1 - iou(np.reshape([t.filter.x[:4] for t in tracks], (-1, 4)), boxes)
        if looks is None or far.size == 0:
            return far
        other = np.array([[1 - t.look @ q for q in looks] for t in tracks])   # cosine distance
        other = np.where((other < .25) & (far < .9), other / 2, 1.)   # only if it is similar, and not far away
        return np.minimum(far, other)

    def step(self, boxes, scores, camera=None, looks=None):
        """One picture. Gives back a list of (number, box, was it an unsure box?)."""
        self.time += 1
        boxes, scores = np.asarray(boxes, float).reshape(-1, 4), np.asarray(scores, float)
        for t in self.tracks:
            t.guess()
            if camera is not None:
                move_with_camera(t.filter, camera)
        high, low = np.where(scores >= self.sure)[0], np.where((scores >= self.unsure) & (scores < self.sure))[0]
        look = (lambda i: None) if looks is None else (lambda i: looks[i])

        pairs, left, free = associate(self.cost(self.tracks, boxes[high], None if looks is None else looks[high]), .8)
        for t, i in pairs:   # first association
            self.tracks[t].give(boxes[high[i]], look(high[i]))
        weak = set()
        if self.two_stages:   # second association
            rest = [t for t in left if self.tracks[t].missed == 0]
            pairs2, _, _ = associate(self.cost([self.tracks[t] for t in rest], boxes[low], None), .5)
            for t, i in pairs2:
                self.tracks[rest[t]].give(boxes[low[i]])
                weak.add(self.tracks[rest[t]].number)
                left.remove(rest[t])
        for t in left:
            self.tracks[t].missed += 1
        for i in free:   # new tracks
            if scores[high[i]] >= self.new:
                self.count += 1
                self.tracks.append(Track(self.count, boxes[high[i]], look(high[i])))
        self.tracks = [t for t in self.tracks if t.missed <= self.wait and not (t.seen == 1 and t.missed)]
        return [(t.number, t.filter.x[:4].copy(), t.number in weak) for t in self.tracks if t.missed == 0]


def move_with_camera(f, A):
    """The camera has moved: all guesses move with it. A is a 2 x 3 matrix: turn, zoom and shift."""
    M = np.kron(np.eye(4), A[:, :2])   # for place, size and both speeds
    f.x = M @ f.x
    f.x[:2] += A[:, 2]
    f.P = M @ f.P @ M.T
