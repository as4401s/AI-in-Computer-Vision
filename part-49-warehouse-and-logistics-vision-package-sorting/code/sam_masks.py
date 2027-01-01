"""Cuts out every thing in a box with SAM 2.1, and compares it with the truth.

SAM has never seen a warehouse. We only give it a grid of points, and for every point it answers with a mask. Then we throw
away the masks that are not certain, the doubles, the floor of the box, and the pieces of a bigger mask.

How to run it:   python sam_masks.py            (one to three minutes; downloads the model the first time, about 180 MB)
What you should see: 22 things are in the box. SAM paints 14 masks. 12 of them are right, and two are only a piece of a thing.
                     The picture ../data/out/masks.jpg shows them.
"""
import json
import os

import cv2
import numpy as np
import torch
from transformers import Sam2Model, Sam2Processor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
MODEL = "facebook/sam2.1-hiera-small"                 # Meta, Apache License 2.0


def all_masks(picture, rows=20, sure=.8, steady=.9):
    """Asks SAM at every point of a grid. Gives back the masks (small, with numbers) and how sure SAM is."""
    processor, model = Sam2Processor.from_pretrained(MODEL), Sam2Model.from_pretrained(MODEL).eval()
    height, width = picture.shape[:2]
    rgb = picture[..., ::-1].copy()
    columns = rows * width // height
    grid = np.stack(np.meshgrid((np.arange(columns) + .5) / columns * width, (np.arange(rows) + .5) / rows * height), -1).reshape(-1, 2)
    masks, scores = [], []
    with torch.no_grad():
        embedding = model.get_image_embeddings(processor(images=rgb, return_tensors="pt")["pixel_values"])    # the picture, only once
        for a in range(0, len(grid), 64):
            points = [[[[float(u), float(v)]] for u, v in grid[a:a + 64]]]
            labels = [[[1]] * len(points[0])]          # 1 means: this point is on the thing
            inputs = processor(images=rgb, input_points=points, input_labels=labels, return_tensors="pt")
            out = model(image_embeddings=embedding, input_points=inputs["input_points"], input_labels=inputs["input_labels"], multimask_output=True)
            m, s = out.pred_masks[0].flatten(0, 1), out.iou_scores[0].flatten()
            stable = (m > 1).flatten(1).sum(1) / (m > -1).flatten(1).sum(1).clamp(min=1)     # does the edge move if we change the limit?
            keep = (s > sure) & (stable > steady)
            masks.append(m[keep])
            scores.append(s[keep])
    return torch.cat(masks), torch.cat(scores)


def only_things(masks, scores, picture, box):
    """Throws away what is not a thing. box: where the inside of the box is."""
    height, width = box.shape
    masks = (torch.nn.functional.interpolate(masks[:, None].float(), (height, width), mode="bilinear")[:, 0] > 0).numpy()
    scores, area = scores.numpy(), masks.reshape(len(masks), -1).sum(1)
    lab = cv2.cvtColor(picture, cv2.COLOR_BGR2LAB).astype(np.float32)
    inside = cv2.erode(box.astype(np.uint8), np.ones((5, 5))) > 0
    near_the_edge = cv2.distanceTransform(box.astype(np.uint8), 2, 5) < width * .06
    plastic = np.median(lab[inside & near_the_edge], 0)                    # the colour of the box itself
    good = []
    for k in range(len(masks)):
        if scores[k] < .9 or not .0025 * box.sum() < area[k] < .3 * box.sum() or (masks[k] & box).sum() < .85 * area[k]:
            continue
        light, a, b = np.median(lab[masks[k]], 0) - plastic
        if np.hypot(a, b) < 14 and abs(light) < 45:                        # it has the colour of the box: that's the floor
            continue
        good.append(k)
    good.sort(key=lambda k: -scores[k])
    kept = []
    for k in good:                                                         # no doubles
        if all((masks[k] & masks[j]).sum() / (masks[k] | masks[j]).sum() < .6 for j in kept):
            kept.append(k)
    kept = [k for k in kept if not any(j != k and area[j] > area[k] and (masks[k] & masks[j]).sum() > .8 * area[k] for j in kept)]
    return masks[kept]


if __name__ == "__main__":
    picture = cv2.imread(os.path.join(DATA, "tote.jpg"))
    with open(os.path.join(DATA, "tote.json")) as f:
        truth = json.load(f)
    half = cv2.resize(picture, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    things, box = [], np.zeros(half.shape[:2], bool)
    for shape in truth["shapes"]:                                          # the outlines that people have drawn
        mask = np.zeros(half.shape[:2], np.uint8)
        cv2.fillPoly(mask, [(np.array(shape["points"]) * half.shape[1] / truth["imageWidth"]).round().astype(np.int32)], 1)
        if shape["label"] == "Tote":
            box |= mask > 0
        else:
            things.append(mask > 0)
    masks = only_things(*all_masks(picture), half, box)
    overlap = np.array([[(m & t).sum() / (m | t).sum() for t in things] for m in masks])
    print(f"{len(things)} things are in the box, SAM paints {len(masks)} masks")
    print(f"{(overlap.max(0) > .5).sum()} things are found, {(overlap.max(1) <= .5).sum()} masks are only a piece of a thing")
    view, rng = half.copy(), np.random.default_rng(1)
    for m, o in zip(masks, overlap.max(1)):
        colour = rng.integers(60, 255, 3) if o > .5 else np.array([60, 60, 255])
        view[m] = (.5 * view[m] + .5 * colour).astype(np.uint8)
    os.makedirs(os.path.join(DATA, "out"), exist_ok=True)
    cv2.imwrite(os.path.join(DATA, "out", "masks.jpg"), view)
