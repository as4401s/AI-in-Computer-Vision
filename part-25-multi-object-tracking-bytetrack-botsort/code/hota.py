"""HOTA: one number for "did it find the things?" and "did it keep the numbers?"

What it needs:   numpy, scipy, tracker.py
What to expect:  the function hota(truth, answer), and a small example: two trackers find all boxes,
                 but one of them changes the number in the middle

truth and answer are lists with one entry per picture: {number: [x, y, width, height]}
Luiten and others, HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking, 2021
"""
from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from tracker import iou


def pairs_of(truth, answer):
    """How often do a true number and an answered number meet? HOTA prefers pairs that stay together."""
    meet = Counter()
    for t, a in zip(truth, answer):
        if t and a:
            o = iou(list(t.values()), list(a.values()))
            share = o / np.maximum(o.sum(0)[None] + o.sum(1)[:, None] - o, 1e-9)
            for i, n in enumerate(t):
                for j, m in enumerate(a):
                    meet[n, m] += share[i, j]
    return meet


def hota(truth, answer, steps=np.arange(.05, .96, .05)):
    """The mean over 19 strict and less strict rules: how much overlap makes a pair?"""
    in_truth, in_answer = Counter(n for t in truth for n in t), Counter(m for a in answer for m in a)
    meet = pairs_of(truth, answer)
    like = {k: v / (in_truth[k[0]] + in_answer[k[1]] - v) for k, v in meet.items()}
    out = []
    for rule in steps:
        together = Counter()
        for t, a in zip(truth, answer):
            if not t or not a:
                continue
            o = iou(list(t.values()), list(a.values()))
            worth = np.array([[like[n, m] for m in a] for n in t]) * 1000 + o
            for i, j in zip(*linear_sum_assignment(-np.where(o >= rule, worth, 0))):
                if o[i, j] >= rule:
                    together[list(t)[i], list(a)[j]] += 1
        hits = sum(together.values())                                              # true boxes that were found
        found = hits / max(1, sum(in_truth.values()) + sum(in_answer.values()) - hits)           # DetA
        kept = sum(c * c / (in_truth[n] + in_answer[m] - c) for (n, m), c in together.items()) / max(1, hits)    # AssA
        out.append((np.sqrt(found * kept), found, kept))
    return np.mean(out, 0)


def switches(truth, answer, rule=.5):
    """How often does a thing get a new number?"""
    last, count = {}, 0
    for t, a in zip(truth, answer):
        if not t or not a:
            continue
        o = iou(list(t.values()), list(a.values()))
        for i, j in zip(*linear_sum_assignment(-o)):
            if o[i, j] >= rule:
                n, m = list(t)[i], list(a)[j]
                count += n in last and last[n] != m
                last[n] = m
    return count


if __name__ == "__main__":
    box = lambda i: [100 + 10 * i, 100, 50, 30]
    truth = [{1: box(i)} for i in range(10)]
    good, change = [{7: box(i)} for i in range(10)], [{7 if i < 5 else 8: box(i)} for i in range(10)]
    half = [{7: box(i)} if i < 5 else {} for i in range(10)]
    for name, answer in (("one number, all the time", good), ("a new number in the middle", change), ("lost in the middle", half)):
        h, d, a = hota(truth, answer)
        print(f"{name:28s} HOTA {h:.2f}   found {d:.2f}   kept {a:.2f}   changes {switches(truth, answer)}")
