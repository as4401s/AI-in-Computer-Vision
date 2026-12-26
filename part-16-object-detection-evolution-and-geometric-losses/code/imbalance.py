"""Many, many empty places and a few objects: the imbalance of a dense detector, and what focal loss does about it.

What it does:    1. counts the anchors of RetinaNet that belong to an object, and the ones that are background
                 2. adds up the loss of all of them, with cross-entropy and with focal loss
                 3. with the COCO labels: the same count for 5,000 photos (python code/imbalance.py instances_val2017.json)
What it needs:   torch, torchvision, pillow
What to expect:  a few lines after about 15 seconds. The count over 5,000 photos needs a few minutes more.
"""
import json
import math
import sys
import torch
from torchvision.ops import box_iou
from detectors import DATA, NAMES, features, load, photo


def anchors_for(height, width):
    """All 9 anchors at every place of the five maps, as RetinaNet makes them. Input size with border."""
    out = []
    for size, stride in ((32, 8), (64, 16), (128, 32), (256, 64), (512, 128)):
        rows, cols = math.ceil(height / stride), math.ceil(width / stride)
        shapes = torch.tensor([[s * size / math.sqrt(r), s * size * math.sqrt(r)] for r in (.5, 1, 2) for s in (1, 2 ** (1 / 3), 2 ** (2 / 3))])
        y, x = torch.meshgrid(torch.arange(rows) * stride, torch.arange(cols) * stride, indexing="ij")
        centre = torch.stack([x, y], -1).reshape(-1, 1, 2)
        out.append(torch.cat([centre - shapes / 2, centre + shapes / 2], -1).reshape(-1, 4))
    return torch.cat(out)


def match(anchors, truth):
    """For every anchor: 1 object (IoU at least 0.5), 0 background (below 0.4), -1 not used. And the number of its object.
    An object without a good anchor gets its best one, so that nobody is forgotten."""
    iou = box_iou(truth, anchors)
    best, which = iou.max(0)
    kind = torch.where(best >= .5, 1, torch.where(best < .4, 0, -1))
    favourite = (iou == iou.max(1, keepdim=True).values).any(0)
    kind[favourite] = 1
    return kind, which


def network_size(width, height):
    """The photo is enlarged until the short side has 800 pixels, or the long side 1,333."""
    scale = min(800 / min(width, height), 1333 / max(width, height))
    return scale, 32 * math.ceil(int(height * scale) / 32), 32 * math.ceil(int(width * scale) / 32)


if __name__ == "__main__":
    truth = json.load(open(DATA / "truth.json"))
    model = load("RetinaNet")
    for name in ("street.jpg", "road.jpg"):
        x, objects = photo(name), truth[name]["objects"]
        batch, maps = features(model, x)
        scale = batch.image_sizes[0][0] / x.shape[1]
        anchors = model.anchor_generator(batch, maps)[0]
        kind, which = match(anchors, torch.tensor([o["box"] for o in objects]) * scale)
        yes, no = int((kind == 1).sum()), int((kind == 0).sum())
        print(f"{name}: {len(objects)} objects, {len(anchors):,d} anchors, {yes} belong to an object, {no:,d} are background, 1 to {no / yes:,.0f}")
        with torch.no_grad():
            logits = model.head.classification_head(maps)[0]                                # [anchors, 91 names]
        target = torch.zeros_like(logits)
        places = torch.where(kind == 1)[0]
        target[places, torch.tensor([NAMES.index(objects[which[i]]["name"]) for i in places])] = 1
        used = kind >= 0
        p = logits.sigmoid()
        right = torch.where(target == 1, p, 1 - p).clamp(1e-7, 1)                           # probability of the right answer
        ce = -right.log()
        weight = torch.where(target == 1, .25, .75)
        for label, loss in (("cross-entropy", ce), ("focal loss", weight * (1 - right) ** 2 * ce)):
            loss = loss.sum(1)
            a, b = float(loss[kind == 1].sum()), float(loss[kind == 0].sum())
            easy = float(loss[(kind == 0) & (p.max(1).values < .1)].sum())
            print(f"  {label:14s} objects {a:9.2f}, background {b:9.2f}, of this easy background {easy:9.2f} = {100 * easy / (a + b):4.1f} % of everything")
    if len(sys.argv) > 1:
        labels = json.load(open(sys.argv[1]))
        boxes = {}
        for a in labels["annotations"]:
            if not a["iscrowd"] and min(a["bbox"][2:]) > 1:
                boxes.setdefault(a["image_id"], []).append(a["bbox"])
        share, ready = [], {}
        for i in labels["images"]:
            if i["id"] in boxes:
                scale, h, w = network_size(i["width"], i["height"])
                b = torch.tensor(boxes[i["id"]]) * scale
                anchors = ready.setdefault((h, w), anchors_for(h, w))
                kind, _ = match(anchors, torch.cat([b[:, :2], b[:, :2] + b[:, 2:]], 1))
                share.append((int((kind == 1).sum()), int((kind == 0).sum())))
        yes, no = torch.tensor(share).T
        ratio = (no / yes).sort().values
        print(f"\n{len(share):,d} photos of COCO: {(yes + no).float().mean():,.0f} anchors per photo, {yes.float().mean():.0f} belong to an object")
        print(f"background to object: middle photo {ratio[len(ratio) // 2]:,.0f} to 1, more than 10,000 to 1 in {100 * (ratio > 10_000).float().mean():.0f} % of the photos")
