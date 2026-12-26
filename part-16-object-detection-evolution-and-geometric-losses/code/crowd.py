"""Where non-maximum suppression fails: objects that stand close together.

What it does:    1. two photos, luggage and zebras, with three thresholds, and with Soft-NMS
                 2. with the COCO labels: how many real objects would a perfect detector lose in the clean-up?
                    (python code/crowd.py instances_val2017.json, the file is in annotations_trainval2017.zip of COCO)
What it needs:   torch, torchvision, pillow
"""
import json
import sys
import torch
from torchvision.ops import box_iou, nms
from detectors import DATA, NAMES, load, photo
from nms import greedy_nms, soft_nms
from one_photo import raw_boxes


def found(boxes, truth, threshold=.5):
    """How many real objects can get a box of their own, with an IoU of at least 0.5? And how many boxes are left over?
    Every box looks for a free object. If the object is taken, the other box has to try another one."""
    fits, owner = box_iou(boxes, truth) >= threshold, {}

    def place(box, tried):
        for o in torch.where(fits[box])[0].tolist():
            if o not in tried:
                tried.add(o)
                if o not in owner or place(owner[o], tried):
                    owner[o] = box
                    return True
        return False

    number = sum(place(b, set()) for b in range(len(boxes)))
    return number, len(boxes) - number


if __name__ == "__main__":
    model, labelled = load("Faster R-CNN"), json.load(open(DATA / "truth.json"))
    for name, word, minimum in (("luggage.jpg", "suitcase", .5), ("zebras.jpg", "zebra", .4)):
        truth = torch.tensor([o["box"] for o in labelled[name]["objects"] if o["name"] == word])
        overlap = box_iou(truth, truth).fill_diagonal_(0)
        print(f"{name}: {len(truth)} times {word} in the labels, largest overlap of two of them: IoU {overlap.max():.2f}")
        boxes, scores, labels = raw_boxes("Faster R-CNN", model, photo(name))
        pick = labels == NAMES.index(word)
        boxes, scores = boxes[pick], scores[pick]
        print(f"  {len(boxes)} boxes before the clean-up, {int((scores > minimum).sum())} of them with a score above {minimum}")
        for t in (.3, .5, .7):
            keep = greedy_nms(boxes, scores, t)
            keep = keep[scores[keep] > minimum]
            print(f"  threshold {t}: {len(keep):2d} boxes, objects found and boxes too many: {found(boxes[keep], truth)}")
        perfect = 0
        for t in range(1, 100):                                             # is there any threshold that solves it?
            keep = greedy_nms(boxes, scores, t / 100)
            perfect += found(boxes[keep[scores[keep] > minimum]], truth) == (len(truth), 0)
        print(f"  thresholds from 0.01 to 0.99 with one box for every object, and none left over: {perfect}")
        keep, value = soft_nms(boxes, scores)
        keep = keep[value > minimum]
        print(f"  Soft-NMS     : {len(keep):2d} boxes, objects found and boxes too many: {found(boxes[keep], truth)}")
    if len(sys.argv) > 1:
        labels = json.load(open(sys.argv[1]))
        names = {c["id"]: c["name"] for c in labels["categories"]}
        groups = {}
        for a in labels["annotations"]:
            if not a["iscrowd"] and min(a["bbox"][2:]) > 1:
                x, y, w, h = a["bbox"]
                groups.setdefault((a["category_id"], a["image_id"]), []).append([x, y, x + w, y + h])
        total, lost, big, big_lost = 0, 0, 0, 0
        per = {}
        for (c, _), b in groups.items():
            b = torch.tensor(b)
            gone = len(b) - len(nms(b, torch.rand(len(b)), .5))
            total, lost = total + len(b), lost + gone
            n = per.setdefault(names[c], [0, 0])
            n[0], n[1] = n[0] + len(b), n[1] + gone
            if len(b) >= 10:
                big, big_lost = big + len(b), big_lost + gone
        print(f"\nCOCO, {total:,d} real objects. A perfect detector with NMS at 0.5 loses {lost:,d} of them, {100 * lost / total:.1f} %.")
        print(f"In groups of 10 and more: {big_lost:,d} of {big:,d}, {100 * big_lost / big:.1f} %")
        for n, (a, b) in sorted(per.items(), key=lambda q: -q[1][1] / q[1][0])[:8]:
            if a > 100:
                print(f"  {n:12s} {b} of {a:,d}, {100 * b / a:.1f} %")
