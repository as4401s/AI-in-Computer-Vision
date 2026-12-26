"""Many answers or one answer: the two heads of YOLO26, on the same photo and on 128 photos of COCO.

What it does:    counts the boxes of both heads before and after the clean-up, and checks if both heads like the same places
What it needs:   the packages of code/yolo_tools.py. COCO128 (7 MB) is downloaded once by the package ultralytics
What to expect:  a table for four photos, and the numbers for COCO128 after about one minute
Try your own:    python code/two_heads.py my_photo.jpg
"""
import sys
from pathlib import Path
import torch
from torchvision.ops import batched_nms
from assigner import alignment
from yolo_tools import load, photo, places, square, two_heads

LIMIT = .25                                                     # boxes with a lower score are not shown


def found(boxes, scores, clean_up):
    """The boxes with a good score. With clean_up, overlapping boxes of the same name are removed (IoU above 0.7)."""
    best, name = scores.max(1)
    sure = best > LIMIT
    boxes, best, name = boxes[sure], best[sure], name[sure]
    if clean_up:
        keep = batched_nms(boxes, best, name, 0.7)
        boxes, best, name = boxes[keep], best[keep], name[keep]
    return boxes, best, name


def compare(model, name):
    """One line for one photo."""
    heads = two_heads(model, photo(name))
    raw = len(found(*heads["one2many"], False)[0])
    clean = len(found(*heads["one2many"], True)[0])
    one = len(found(*heads["one2one"], False)[0])
    print(f"{Path(name).name:14s} first head: {raw:4d} boxes, after the clean-up {clean:3d}   |   second head, no clean-up: {one:3d}")


def coco128():
    """The 128 photos with their labels: (path, names, boxes)."""
    from ultralytics.data.utils import check_det_dataset
    folder = Path(check_det_dataset("coco128.yaml")["train"])
    for path in sorted(folder.glob("*.jpg")):
        label = Path(str(path).replace("images", "labels")).with_suffix(".txt")
        if label.exists() and label.read_text().strip():
            t = torch.tensor([[float(v) for v in line.split()] for line in label.read_text().strip().split("\n")])
            yield path, t[:, 0].long(), t[:, 1:]


def agreement(model):
    """Take the favourite place of the second head for every object. Which number does it have in the list of the first head?"""
    ranks, many, one = [], [], []
    for path, names, xywh in coco128():
        image = photo(str(path))
        h, w = image.shape[:2]
        _, scale, bars = square(image)
        centres = (places()[0] - torch.tensor(bars)) / scale
        x, y, bw, bh = (xywh * torch.tensor([w, h, w, h])).T
        truth = torch.stack([x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2], 1)
        heads = two_heads(model, image)
        for number, box in zip(names, truth):
            (m1, iou1), (m2, iou2) = [alignment(centres, b, s[:, number], box) for b, s in (heads["one2many"], heads["one2one"])]
            if m2.max() < .05 or (m1 > 0).sum() < 10:           # the network has not found it, or it is tiny
                continue
            ranks.append(int((m1 > m1[m2.argmax()]).sum()) + 1)
            many.append(int(((heads["one2many"][1][:, number] > LIMIT) & (iou1 > .5)).sum()))
            one.append(int(((heads["one2one"][1][:, number] > LIMIT) & (iou2 > .5)).sum()))
    r, many, one = torch.tensor(ranks), torch.tensor(many).float(), torch.tensor(one).float()
    print(f"\nCOCO128: {len(r)} objects")
    print(f"the favourite place of the second head is the best one of the first head: {(r == 1).float().mean():.0%}, among the best ten: {(r <= 10).float().mean():.1%}")
    seen = many > 0
    print(f"boxes for one object that was found: first head {many[seen].mean():.1f}, second head {one[seen].mean():.1f}")
    print(f"second head: no box {(one[seen] == 0).float().mean():.0%}, one box {(one[seen] == 1).float().mean():.0%}, two or more {(one[seen] > 1).float().mean():.0%}")


if __name__ == "__main__":
    model = load()
    for name in sys.argv[1:] or ("street.jpg", "luggage.jpg", "zebras.jpg", "road.jpg"):
        compare(model, name)
    if len(sys.argv) == 1:
        agreement(model)
