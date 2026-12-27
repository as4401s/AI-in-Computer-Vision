"""The marks of a detector: average precision, mAP 50 to 95, and the share of small, medium and large objects that it finds.

It follows the rules of the COCO benchmark: 100 answers for each photo at most, and ten limits for the overlap, from 0.50 to 0.95.

What it needs:   numpy (pycocotools only for the check at the end)
What to expect:  run alone, it compares our marks with the marks of the official COCO program: they are the same
"""
import json
import numpy as np
from loco_tools import DATA, NAMES, iou

LIMITS = np.linspace(.5, .95, 10)
SIZES = {"small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e10)}           # in pixels of the photo


def load(detector, part):
    """The answers of a detector for one part, and the truth: two lists with one entry for each photo."""
    truth = [(np.array(p["names"]), np.array(p["boxes"], float).reshape(-1, 4)) for p in json.loads((DATA / "split.json").read_text())[part]]
    raw = json.loads((DATA / f"results/{detector}.json").read_text())[part]
    answers = []
    for a in raw:
        a = np.array(a, float).reshape(-1, 6)
        a = a[np.argsort(-a[:, 4], kind="stable")][:100]                                         # the 100 surest answers
        answers.append((a[:, 5].astype(int), a[:, 4], a[:, :4]))
    return answers, truth


def match(boxes, true_boxes, limit):
    """Give every answer, the surest one first, the free object with the largest overlap. -1 means: there is none."""
    overlap, found = iou(boxes, true_boxes), np.full(len(boxes), -1)
    for k in range(len(boxes)):
        if len(true_boxes) and overlap[k].max() >= limit:
            found[k] = overlap[k].argmax()
            overlap[:, found[k]] = -1                                                            # this object is taken
    return found


def average_precision(score, right, objects):
    """The area below the curve of precision and recall, read at 101 places."""
    if objects == 0:
        return np.nan
    order = np.argsort(-np.asarray(score), kind="stable")
    hits = np.cumsum(np.asarray(right, float)[order])
    precision, recall = hits / np.arange(1, len(hits) + 1), hits / objects
    precision = np.maximum.accumulate(precision[::-1])[::-1]                                     # no steps down on the way to the left
    place = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.append(precision, 0)[np.minimum(place, len(precision))].mean())


def marks(answers, truth):
    """The average precision for every name and every limit [names, 10]."""
    out = np.full((len(NAMES), len(LIMITS)), np.nan)
    for n in range(len(NAMES)):
        for j, limit in enumerate(LIMITS):
            score, right = [], []
            for (an, s, b), (tn, tb) in zip(answers, truth):
                found = match(b[an == n], tb[tn == n], limit)
                score.append(s[an == n]), right.append(found >= 0)
            out[n, j] = average_precision(np.concatenate(score), np.concatenate(right), sum(int((tn == n).sum()) for tn, _ in truth))
    return out


def found_by_size(answers, truth, limit=.5, sure=0.):
    """How many of the small, medium and large objects are found? size -> (found, all)"""
    out = {size: [0, 0] for size in SIZES}
    for (an, s, b), (tn, tb) in zip(answers, truth):
        area = (tb[:, 2] - tb[:, 0]) * (tb[:, 3] - tb[:, 1])
        hit = np.zeros(len(tb), bool)
        for n in range(len(NAMES)):
            keep, mine = (an == n) & (s >= sure), np.flatnonzero(tn == n)
            found = match(b[keep], tb[mine], limit)
            hit[mine[found[found >= 0]]] = True
        for size, (low, high) in SIZES.items():
            fits = (area >= low) & (area < high)
            out[size][0] += int(hit[fits].sum())
            out[size][1] += int(fits.sum())
    return out


def official(answers, truth):
    """The same with the program of the COCO team: mAP 50 to 95, and mAP 50."""
    import contextlib, io
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    wide = lambda b: [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
    true = [dict(image_id=k, category_id=int(n), bbox=wide(b), area=wide(b)[2] * wide(b)[3], iscrowd=0)
            for k, (tn, tb) in enumerate(truth) for n, b in zip(tn, tb)]
    said = [dict(image_id=k, category_id=int(n), bbox=wide(b), score=float(s)) for k, (an, ss, bb) in enumerate(answers) for n, s, b in zip(an, ss, bb)]
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO()
        coco.dataset = dict(images=[dict(id=k) for k in range(len(truth))], annotations=[dict(a, id=i + 1) for i, a in enumerate(true)],
                            categories=[dict(id=n, name=name) for n, name in enumerate(NAMES)])
        coco.createIndex()
        test = COCOeval(coco, coco.loadRes(said), "bbox")
        test.evaluate(), test.accumulate(), test.summarize()
    return test.stats[0], test.stats[1]


if __name__ == "__main__":
    for detector in ("yolo26n", "rfdetr"):
        for part in ("test_same", "test_new"):
            data = load(detector, part)
            ap = marks(*data)
            other_all, other_50 = official(*data)
            print(f"{detector:8s} {part:10s} mAP 50 to 95: ours {ap.mean():.4f}, official {other_all:.4f}     mAP 50: ours {ap[:, 0].mean():.4f}, official {other_50:.4f}")
