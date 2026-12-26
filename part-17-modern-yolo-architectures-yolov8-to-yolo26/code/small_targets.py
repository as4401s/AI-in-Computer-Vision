"""Tiny objects between the places: why YOLO26 makes them larger for the assignment (STAL).

What it does:    counts for real labels how many objects have no place of the three maps inside of their box
What it needs:   torch, numpy, ultralytics (it downloads COCO128 once, 7 MB)
What to expect:  a few lines, in a few seconds
More photos:     python code/small_targets.py instances_val2017.json   (label file from the COCO website)
"""
import json
import sys
import numpy as np


def inside(boxes, size=640):
    """How many of the 8,400 places have their centre inside of each box?"""
    total = np.zeros(len(boxes), int)
    for step in (8, 16, 32):
        centres = (np.arange(size // step) + .5) * step
        columns = (centres > boxes[:, [0]]) & (centres < boxes[:, [2]])
        rows = (centres > boxes[:, [1]]) & (centres < boxes[:, [3]])
        total += columns.sum(1) * rows.sum(1)
    return total


def enlarge(boxes, smallest=8, side=16):
    """STAL, paper version: a side below 8 pixels counts as 16 pixels. Only for the choice of places, not for the target."""
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2
    size = boxes[:, 2:] - boxes[:, :2]
    size = np.where(size < smallest, side, size)
    return np.concatenate([centre - size / 2, centre + size / 2], 1)


def labels(file=None):
    """All boxes in pixels of the 640 x 640 square."""
    if file:                                                    # the large label file of COCO
        d = json.load(open(file))
        sizes = {i["id"]: (i["width"], i["height"]) for i in d["images"]}
        items = [(sizes[a["image_id"]], a["bbox"]) for a in d["annotations"] if not a["iscrowd"]]
    else:                                                       # the 128 photos
        from two_heads import coco128
        import cv2
        items = []
        for path, _, xywh in coco128():
            h, w = cv2.imread(str(path)).shape[:2]
            items += [((w, h), ((x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h)) for x, y, bw, bh in xywh.tolist()]
    out = []
    for (w, h), (x, y, bw, bh) in items:
        s = min(640 / w, 640 / h)
        left, top = (640 - round(w * s)) / 2, (640 - round(h * s)) / 2
        out.append((x * s + left, y * s + top, (x + bw) * s + left, (y + bh) * s + top))
    return np.array(out)


if __name__ == "__main__":
    boxes = labels(sys.argv[1] if len(sys.argv) > 1 else None)
    before, after = inside(boxes), inside(enlarge(boxes))
    print(f"{len(boxes):,d} labelled objects")
    print(f"no place inside of the box:   {(before == 0).sum():4d}  ({(before == 0).mean():.1%})")
    print(f"the same after the enlarging: {(after == 0).sum():4d}")
