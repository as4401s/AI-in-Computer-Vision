"""How good are automatic labels? We compare them with the labels of people.

A label is right when a person has drawn the same name at the same place (overlap of at least one half).

What it needs:   numpy. The answers of the three detectors are stored in data/results
What to expect:  for each detector alone, and for the consensus: how many labels are right, and how many objects have a label
"""
import json
import numpy as np
from consensus import agree
from open_tools import DATA, iou

DETECTORS = ("GroundingDINO", "OWL", "YOLOWorld")


def compare(photos, labels, names):
    """right: how many labels, their share that is right, the share of all objects that is found; and the same for every name."""
    right, given, there = np.zeros(names), np.zeros(names), np.zeros(names)
    for photo in photos:
        boxes, n_true = np.array(photo["boxes"], float).reshape(-1, 4), np.array(photo["names"])
        there += np.bincount(n_true, minlength=names)
        used = set()
        for *box, s, n in sorted(labels[photo["file"]], key=lambda q: -q[4]):
            given[n] += 1
            free = [i for i in range(len(boxes)) if n_true[i] == n and i not in used]      # every object counts only once
            if free:
                fit = iou([box], boxes[free])[0]
                if fit.max() >= .5:
                    used.add(free[fit.argmax()])
                    right[n] += 1
    return given, right, there


def report(title, photos, answers, phrases):
    print(f"{title}: {len(photos)} photos, {sum(len(p['names']) for p in photos):,} objects with a label from a person")
    files = [p["file"] for p in photos]
    rows = [(name, answers[k]) for k, name in enumerate(DETECTORS)]
    rows += [(f"at least {v} of 3", {f: agree([a[f] for a in answers], votes=v) for f in files}) for v in (2, 3)]
    for name, labels in rows:
        given, right, there = compare(photos, labels, len(phrases))
        print(f"   {name:15s} {int(given.sum()):6,} labels   right {100 * right.sum() / given.sum():3.0f} %   objects found {100 * right.sum() / there.sum():3.0f} %")
    given, right, there = compare(photos, rows[3][1], len(phrases))
    print("   two votes, right / found: " + ", ".join(f"{p} {100 * r / max(g, 1):.0f} / {100 * r / t:.0f}" for p, g, r, t in zip(phrases, given, right, there)))


if __name__ == "__main__":
    from auto_label import TABLE
    load = lambda name: [json.loads((DATA / f"results/{name}_{d}.json").read_text()) for d in DETECTORS]
    report("Things on a table (COCO)", json.loads((DATA / "table.json").read_text()), load("table"), TABLE)
    report("Warehouse (LOCO)", json.loads((DATA / "warehouse.json").read_text()), load("warehouse"),
           ["a wooden pallet", "a plastic crate", "a wire mesh container", "a pallet jack", "a forklift"])
