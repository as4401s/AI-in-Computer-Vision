"""How many clicks does a thing need? An automatic clicker plays the person: it always clicks on the largest mistake.

What it needs:   torch, transformers, numpy, opencv-python, and the 100 photos of COCO from part 21
                 (its panoptic_coco.py fetches them); 156 MB of weights (SAM 2.1 tiny, Apache 2.0)
What to expect:  the mean overlap (IoU) after one click, after two clicks, and so on; some minutes

The rule of the clicker: compare the mask with the truth. Something is missing: a plus in the middle of the missing part.
Something is too much: a minus in the middle of the extra part. The larger one of the two mistakes comes first.
"""
import json
import pathlib
import zipfile

import cv2
import numpy as np
import torch
from transformers import Sam2Model, Sam2Processor

NAME = "facebook/sam2.1-hiera-tiny"
COCO = pathlib.Path(__file__).resolve().parents[2] / "part-21-semantic-instance-panoptic-segmentation/data/coco"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data/results"
torch.set_grad_enabled(False)


class Pen:
    """SAM 2.1 for one picture: it looks once, and then answers every list of clicks."""
    model = processor = None

    def __init__(self, picture):
        if Pen.model is None:
            Pen.model, Pen.processor = Sam2Model.from_pretrained(NAME).eval(), Sam2Processor.from_pretrained(NAME)
        self.picture = picture[:, :, ::-1].copy()
        x = self.processor(images=self.picture, return_tensors="pt")
        self.seen = self.model.get_image_embeddings(x["pixel_values"])

    def ask(self, points, signs, last=None):
        """The mask for these clicks. The last answer goes in again, so that the network can improve it."""
        x = self.processor(images=self.picture, input_points=[[points]], input_labels=[[signs]], return_tensors="pt")
        out = self.model(image_embeddings=self.seen, input_points=x["input_points"], input_labels=x["input_labels"],
                         input_masks=last, multimask_output=len(points) == 1)      # one click: three answers
        best = int(out.iou_scores[0, 0].argmax())
        mask = self.processor.post_process_masks(out.pred_masks, x["original_sizes"])[0][0][best].numpy()
        return mask, out.pred_masks[:, 0, best:best + 1]


def overlap(a, b):
    """Intersection over union."""
    return (a & b).sum() / max(1, (a | b).sum())


def deepest(area):
    """The point that is furthest away from the edge, and how far that is."""
    way = cv2.distanceTransform(np.pad(area, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(way.argmax(), way.shape)
    return [float(x), float(y)], way.max()


def next_click(mask, truth):
    """Where would a person click now, and is it a plus or a minus?"""
    missing, extra = truth & ~mask, mask & ~truth
    (p, a), (q, b) = deepest(missing), deepest(extra)
    return (p, 1) if a >= b else (q, 0)


def session(pen, truth, clicks=8):
    """Click after click. Gives back all masks and all clicks."""
    mask, last, points, signs, masks = np.zeros_like(truth), None, [], [], []
    for _ in range(clicks):
        point, sign = next_click(mask, truth)
        points.append(point)
        signs.append(sign)
        mask, last = pen.ask(points, signs, last)
        masks.append(mask)
    return masks, points, signs


def things(limit=100):
    """Photo after photo, with the masks of two things: not too small, not a crowd."""
    notes, store = json.load(open(COCO / "panoptic_val2017.json")), zipfile.ZipFile(COCO / "panoptic_val2017.zip")
    kinds = {c["id"]: c["isthing"] for c in notes["categories"]}
    for note in notes["annotations"]:
        photo = COCO / "photos" / note["file_name"].replace(".png", ".jpg")
        if not photo.exists() or limit == 0:
            continue
        png = np.frombuffer(store.read("panoptic_val2017/" + note["file_name"]), np.uint8)
        ids = cv2.imdecode(png, 1)[:, :, ::-1].astype(int) @ [1, 256, 65536]      # a colour stands for a number
        good = [s for s in note["segments_info"] if kinds[s["category_id"]] and not s["iscrowd"]
                and s["area"] > .01 * ids.size]
        if good:
            limit -= 1
            yield cv2.imread(str(photo)), [ids == s["id"] for s in sorted(good, key=lambda s: -s["area"])[:2]]


if __name__ == "__main__":
    rows, photos = [], 0
    for photo, truths in things():
        pen, photos = Pen(photo), photos + 1
        for truth in truths:
            masks, _, _ = session(pen, truth)
            rows.append([overlap(m, truth) for m in masks])
        if photos % 20 == 0:
            print(photos, "photos", np.mean(rows, 0).round(3), flush=True)
    rows = np.array(rows)
    print(f"{photos} photos, {len(rows)} things, SAM 2.1 (tiny)")
    for i, v in enumerate(rows.mean(0)):
        print(f"   {i + 1} click{'s' if i else ' '}  mean IoU {v:.2f}   {100 * (rows[:, i] > .85).mean():3.0f} % of the things above 0.85")
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "clicks.npy", rows)
