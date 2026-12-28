"""Panoptic quality: how good are the outlines, and how many things were found?

What it needs:   numpy
What to expect:  a small example with four real things and four answers
"""
import numpy as np


def pq(truth, answer):
    """Two maps with a number for every thing (0 = nothing). Gives PQ, SQ, RQ, and the pairs, extras and misses."""
    pairs, n = np.unique(np.stack([truth.ravel(), answer.ravel()]), axis=1, return_counts=True)
    t_area = dict(zip(*np.unique(truth, return_counts=True)))
    a_area = dict(zip(*np.unique(answer, return_counts=True)))
    ious = []
    for (t, a), both in zip(pairs.T, n):
        if t and a:
            iou = both / (t_area[t] + a_area[a] - both)          # shared area, divided by the whole area
            if iou > .5:                                         # more than one half: only one answer can do that
                ious.append(iou)
    tp = len(ious)
    fn = len(t_area) - (0 in t_area) - tp                        # things that nobody has found
    fp = len(a_area) - (0 in a_area) - tp                        # answers without a thing
    sq = sum(ious) / max(tp, 1)
    rq = tp / max(tp + fp / 2 + fn / 2, 1e-9)
    return sq * rq, sq, rq, tp, fp, fn


if __name__ == "__main__":
    truth = np.zeros((10, 40), int)
    truth[1:9, 1:9], truth[1:9, 11:19], truth[1:9, 21:29], truth[1:9, 31:39] = 1, 2, 3, 4
    answer = np.zeros((10, 40), int)
    answer[1:9, 1:9], answer[3:9, 11:19], answer[1:9, 27:35], answer[0:1, 20:26] = 1, 2, 3, 4
    quality, sq, rq, tp, fp, fn = pq(truth, answer)
    print(f"right {tp}, extra {fp}, missed {fn}")
    print(f"SQ {sq:.3f}  x  RQ {rq:.3f}  =  PQ {quality:.3f}")
