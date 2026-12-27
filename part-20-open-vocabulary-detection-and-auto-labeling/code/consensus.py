"""The consensus filter: a box becomes a label only if at least two of three detectors have seen the same thing there.

What it needs:   numpy
What to expect:  run alone, it shows the filter on a small example with three detectors
"""
import numpy as np
from open_tools import iou


def agree(answers, votes=2, limit=.5):
    """answers: one list per detector, each answer is [left, top, right, bottom, certainty, name]."""
    free = [[d, *a] for d, one in enumerate(answers) for a in one]         # all answers in one list, with the number of the detector
    free.sort(key=lambda q: -q[5])
    labels = []
    while free:
        first = free.pop(0)                                                # the surest answer that is still free
        group = [first]
        for d in {q[0] for q in free if q[0] != first[0]}:                 # from every other detector: the best box
            same = [q for q in free if q[0] == d and q[6] == first[6]]
            if same:
                fit = iou([first[1:5]], [q[1:5] for q in same])[0]
                if fit.max() >= limit:
                    group.append(same[fit.argmax()])
                    free.remove(same[fit.argmax()])
        if len(group) >= votes:
            box = np.median([q[1:5] for q in group], axis=0) if len(group) > 2 else np.mean([q[1:5] for q in group], axis=0)
            labels.append([*box.round(1).tolist(), round(float(np.mean([q[5] for q in group])), 3), first[6]])
    return labels


if __name__ == "__main__":
    a = [[100, 100, 200, 200, .80, 0], [400, 100, 460, 180, .45, 0]]
    b = [[104, 96, 204, 204, .60, 0]]
    c = [[96, 104, 208, 196, .50, 0], [600, 300, 700, 380, .30, 0]]
    print("Three detectors give", len(a), len(b), "and", len(c), "answers")
    for label in agree([a, b, c]):
        print("   label:", label)
