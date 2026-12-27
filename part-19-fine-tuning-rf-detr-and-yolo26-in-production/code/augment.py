"""New training photos from old ones, with Kornia: mosaic, mixup and perspective. The boxes move with the photos.

Kornia works on a whole batch of photos at the same time, and with .to("cuda") it does all of this on the graphics card.

What it needs:   torch, kornia (tested with version 0.9.2), opencv-python, and the photos from get_photos.py
What to expect:  data/results/augment.jpg with four photos, and three new versions of them, with their boxes
"""
import json
import time
import cv2
import kornia.augmentation as K
import numpy as np
import torch
from loco_tools import DATA

SIDE = 640
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def batch_of(files, truth):
    """The square in the middle of each photo -> one block [4, 3, 640, 640], and the boxes [4, most boxes, 4], filled up with zeros."""
    photos, boxes = [], torch.zeros(len(files), max(len(truth[f]) for f in files), 4)
    for k, f in enumerate(files):
        photo = cv2.imread(str(DATA / "loco/images/train" / f))
        h, w = photo.shape[:2]
        side = min(h, w)
        left, top = (w - side) // 2, (h - side) // 2
        square = cv2.resize(photo[top:top + side, left:left + side], (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        photos.append(torch.from_numpy(square).permute(2, 0, 1).float() / 255)
        moved = (torch.tensor(truth[f]) - torch.tensor([left, top, left, top])) * SIDE / side
        boxes[k, :len(moved)] = moved.clip(0, SIDE)
    return torch.stack(photos).to(DEVICE), boxes.to(DEVICE)


KEYS = ["input", "bbox_xyxy"]
mosaic = K.AugmentationSequential(K.RandomMosaic((SIDE, SIDE), p=1), data_keys=KEYS)
perspective = K.AugmentationSequential(K.RandomPerspective(.4, p=1), data_keys=KEYS)


def mixup(photos, boxes, share=.5):
    """Lay every photo over the next one, like two slides in a projector. The new photo keeps the boxes of both."""
    other = photos.roll(1, 0), boxes.roll(1, 0)
    return share * photos + (1 - share) * other[0], torch.cat([boxes, other[1]], 1)


def draw(photo, boxes):
    """One photo of the batch with its boxes."""
    out = (photo.permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8).copy()
    for x0, y0, x1, y1 in boxes.cpu().numpy():
        if min(x1 - x0, y1 - y0) > 3:
            cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), (80, 190, 255), 2, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    coco = json.loads((DATA / "loco/images/train/_annotations.coco.json").read_text())
    truth = {i["file_name"]: [] for i in coco["images"]}
    name = {i["id"]: i["file_name"] for i in coco["images"]}
    for a in coco["annotations"]:
        x, y, w, h = a["bbox"]
        truth[name[a["image_id"]]].append([x, y, x + w, y + h])
    files = [f for f in sorted(truth) if 6 <= len(truth[f]) <= 25][::9][:4]
    torch.manual_seed(3)
    photos, boxes = batch_of(files, truth)
    rows = [[draw(*q) for q in zip(photos, boxes)]]
    for title, change in (("mosaic", mosaic), ("mixup", mixup), ("perspective", perspective)):
        new, times = change(photos, boxes), []
        for _ in range(25):                                    # the first call is always slower, so we measure 25 more
            start = time.time()
            change(photos, boxes)
            times.append(1000 * (time.time() - start) / len(files))
        print(f"{title:12s} {np.median(times):5.1f} ms for each photo on {DEVICE}, boxes {list(boxes.shape)} -> {list(new[1].shape)}")
        rows.append([draw(*q) for q in zip(*new)])
    cv2.imwrite(str(DATA / "results/augment.jpg"), np.vstack([np.hstack(r) for r in rows]))
