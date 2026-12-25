"""All metrics of this video, from scratch.

What it does : confusion matrix, accuracy, precision, recall, F1, ROC curve and AUC, IoU of two boxes, average precision, calibration error
What it needs: numpy. If scikit-learn is installed, the results are compared with it
Run          : python code/metrics.py
"""
import numpy as np


def confusion(truth, answer, kinds=2):
    """A table: one row for every true kind, one column for every answer."""
    table = np.zeros((kinds, kinds), int)
    for t, a in zip(truth, answer):
        table[t, a] += 1
    return table


def scores(table):
    """Accuracy, precision, recall and F1 of a 2 x 2 table. Kind 1 is what we are looking for."""
    (tn, fp), (fn, tp) = table
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(accuracy=(tp + tn) / table.sum(), precision=precision, recall=recall, f1=f1)


def roc(truth, score):
    """Move the threshold from high to low. After every example: how many of the sick are found, and how many of the healthy get a false alarm?"""
    order = np.argsort(-score, kind="stable")
    truth, score = np.asarray(truth)[order], np.asarray(score)[order]
    last = np.append(np.diff(score) != 0, True)                 # examples with the same score belong together
    found = np.cumsum(truth == 1)[last] / (truth == 1).sum()
    alarm = np.cumsum(truth == 0)[last] / (truth == 0).sum()
    return np.append(0, alarm), np.append(0, found)


def auc(alarm, found):
    """The area under the ROC curve, as a sum of small trapezoids."""
    return float((np.diff(alarm) * (found[1:] + found[:-1]) / 2).sum())


def iou(a, b):
    """Intersection over union of two boxes (x1, y1, x2, y2)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    area = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    return both / (area(a) + area(b) - both)


def average_precision(correct, score, total):
    """Area under the precision-recall curve. correct: is this box right? total: how many real objects are there?"""
    order = np.argsort(-np.asarray(score), kind="stable")
    hits = np.cumsum(np.asarray(correct, bool)[order])
    precision, recall = hits / np.arange(1, len(hits) + 1), hits / total
    precision = np.maximum.accumulate(precision[::-1])[::-1]    # the curve only goes down
    return float((np.diff(np.append(0, recall)) * precision).sum())


def calibration(confidence, right, bins=10):
    """Sort the answers by confidence into bins, and compare: how sure was it, and how often was it right?"""
    confidence, right = np.asarray(confidence, float), np.asarray(right, float)
    place = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = [(confidence[place == b].mean(), right[place == b].mean(), (place == b).sum()) for b in range(bins) if (place == b).any()]
    error = sum(n * abs(c - r) for c, r, n in rows) / len(confidence)
    return error, rows


if __name__ == "__main__":
    # 1,000 people, 10 of them are sick. The model finds 8 of them, and gives 40 false alarms
    truth = np.array([1] * 10 + [0] * 990)
    answer = np.array([1] * 8 + [0] * 2 + [1] * 40 + [0] * 950)
    table = confusion(truth, answer)
    print("confusion matrix\n", table)
    print({k: round(float(v), 3) for k, v in scores(table).items()})
    print("a model that always says healthy:", {k: round(float(v), 3) for k, v in scores(confusion(truth, truth * 0)).items()})
    print("IoU:", round(iou((0, 0, 4, 4), (2, 0, 6, 4)), 2))
    try:
        from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
    except ImportError:
        raise SystemExit
    chance = np.random.RandomState(0)
    t = chance.randint(0, 2, 500)
    s = np.round(t * 0.4 + chance.rand(500), 2)
    p, r, f, _ = precision_recall_fscore_support(t, s > 0.7, average="binary")
    own = scores(confusion(t, (s > 0.7).astype(int)))
    print(f"compared with scikit-learn: AUC {auc(*roc(t, s)):.4f} and {roc_auc_score(t, s):.4f}, precision {own['precision']:.4f} and {p:.4f}, recall {own['recall']:.4f} and {r:.4f}, F1 {own['f1']:.4f} and {f:.4f}")
