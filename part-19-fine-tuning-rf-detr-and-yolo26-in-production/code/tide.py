"""Why does a detector lose marks? The six errors of TIDE (Bolya and colleagues, 2020).

Every wrong answer gets exactly one name:
   place        the name is right, but the box fits badly (overlap 0.1 to 0.5)
   name         the box fits, but the name is wrong
   twice        the object was already found by a surer answer
   background   there is nothing (overlap below 0.1)
   both         the name is wrong, and the box fits badly
   missed       an object that no answer comes close to
Then we repair one kind of error at a time and calculate the mark again. The gain shows how expensive this error is.

What it needs:   numpy (tidecv only for the check with  python tide.py check)
What to expect:  for both detectors and both tests, the number of errors and the gain in mAP 50
"""
import sys
import numpy as np
from loco_tools import NAMES, iou
from measures import average_precision, load, match

ERRORS = ["name", "place", "both", "twice", "background", "missed"]


def sort_errors(answers, truth, good=.5, touch=.1):
    """All answers with the name of their error ("" = right), and all objects that were missed."""
    rows, missed = [], []                                                    # row: photo, name, score, error, object that it meant
    for k, ((an, s, b), (tn, tb)) in enumerate(zip(answers, truth)):
        overlap = iou(b, tb) if len(tb) else np.zeros((len(b), 1))
        same = (an[:, None] == tn[None]) if len(tb) else np.zeros((len(b), 1), bool)
        owner = np.full(len(b), -1)
        for n in range(len(NAMES)):
            mine, theirs = np.flatnonzero(an == n), np.flatnonzero(tn == n)
            found = match(b[mine], tb[theirs], good)
            owner[mine[found >= 0]] = theirs[found[found >= 0]]
        taken, near = set(owner[owner >= 0].tolist()), set()
        for i in range(len(b)):
            right_name, other_name = overlap[i] * same[i], overlap[i] * ~same[i]
            if owner[i] >= 0:
                error, meant = "", owner[i]
            elif touch <= right_name.max() <= good:
                error, meant = "place", right_name.argmax()
            elif other_name.max() >= good:
                error, meant = "name", other_name.argmax()
            elif right_name.max() >= good:
                error, meant = "twice", -1
            elif overlap[i].max() <= touch:
                error, meant = "background", -1
            else:
                error, meant = "both", -1
            if error in ("place", "name"):
                near.add(int(meant))
                if meant in taken:                                           # its object is already found: there is nothing to repair
                    meant = -1
            rows.append((k, int(an[i]), float(s[i]), error, int(meant)))
        missed += [(k, int(tn[j])) for j in range(len(tn)) if j not in taken and j not in near]
    return rows, missed


def mark(rows, objects):
    """mAP 50 for a list of (name, score, right)."""
    out = []
    for n in range(len(NAMES)):
        mine = [(s, right) for name, s, right in rows if name == n]
        out.append(average_precision([m[0] for m in mine], [m[1] for m in mine], objects[n]) if mine else 0.)
    return float(np.mean(out))


def repaired(rows, missed, objects, truth, error):
    """The list of answers after one kind of error is repaired."""
    objects, out, best = list(objects), [], {}
    for r, (k, name, s, e, meant) in enumerate(rows):                        # if several answers mean the same object, the surest one gets it
        if e == error and meant >= 0 and s > best.get((k, meant), (-1, 0))[0]:
            best[k, meant] = (s, r)
    for r, (k, name, s, e, meant) in enumerate(rows):
        if e != error:
            out.append((name, s, e == ""))
        elif meant >= 0 and best[k, meant][1] == r:
            out.append((int(truth[k][0][meant]), s, True))                   # the name or the place is put right
    if error == "missed":
        for _, name in missed:
            objects[name] -= 1
    return out, objects


def report(answers, truth):
    """error -> (how many, gain in mAP 50)"""
    rows, missed = sort_errors(answers, truth)
    objects = [sum(int((tn == n).sum()) for tn, _ in truth) for n in range(len(NAMES))]
    before = mark([(name, s, e == "") for _, name, s, e, _ in rows], objects)
    many = {e: sum(r[3] == e for r in rows) for e in ERRORS} | {"missed": len(missed)}
    return before, {e: (many[e], mark(*repaired(rows, missed, objects, truth, e)) - before) for e in ERRORS}


def check(answers, truth):
    """The same with the program of the TIDE team."""
    import tidecv
    true, said = tidecv.Data("true"), tidecv.Data("said")
    wide = lambda b: [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]
    for n, name in enumerate(NAMES):
        true.add_class(n, name), said.add_class(n, name)
    for k, ((an, s, b), (tn, tb)) in enumerate(zip(answers, truth)):
        for n, q in zip(tn, tb):
            true.add_ground_truth(k, int(n), wide(q))
        for n, p, q in zip(an, s, b):
            said.add_detection(k, int(n), float(p), wide(q))
    tool = tidecv.TIDE()
    run = tool.evaluate(true, said, mode=tidecv.TIDE.BOX)
    gain = tool.get_main_errors()[run.preds.name]
    return run.ap / 100, {e: gain[short] / 100 for e, short in zip(ERRORS, ("Cls", "Loc", "Both", "Dupe", "Bkg", "Miss"))}


if __name__ == "__main__":
    for detector in ("yolo26n", "rfdetr"):
        for part in ("test_same", "test_new"):
            data = load(detector, part)
            before, errors = report(*data)
            print(f"{detector:8s} {part:10s} mAP 50 = {before:.3f}     " + "   ".join(f"{e} {n:,} (+{g:.3f})" for e, (n, g) in errors.items()))
            if "check" in sys.argv:
                theirs, gain = check(*data)
                print(f"{'':8s} {'official':10s} mAP 50 = {theirs:.3f}     " + "   ".join(f"{e} (+{g:.3f})" for e, g in gain.items()))
