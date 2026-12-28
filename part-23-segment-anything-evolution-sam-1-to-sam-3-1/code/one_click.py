"""SAM 1 on one photo: one click and three answers, a second click, a box, and a click on every place.

What it needs:   torch, transformers, numpy, opencv-python; 375 MB of weights (Apache 2.0) and one clip in the first run
What to expect:  the time for the picture and for one click, the three answers with their scores, and pictures
                 in data/results
"""
import functools
import time

import cv2
import numpy as np
import torch
from transformers import SamModel, SamProcessor

from clips import DATA, frames

NAME = "facebook/sam-vit-base"
OUT = DATA / "results"
COLOURS = [(63, 210, 255), (255, 170, 60), (110, 220, 90), (180, 110, 255), (90, 120, 255), (230, 220, 90)]
torch.set_grad_enabled(False)


@functools.lru_cache
def network():
    """SAM 1 with the small encoder ViT-B, loaded only once."""
    return SamModel.from_pretrained(NAME).eval(), SamProcessor.from_pretrained(NAME)


class Scissors:
    """Looks at a photo once. After that, every click costs only a moment."""

    def __init__(self, picture):
        self.model, self.processor = network()
        self.picture = picture[:, :, ::-1].copy()                        # SAM wants red, green, blue
        x = self.processor(self.picture, return_tensors="pt")
        start = time.time()
        self.look = self.model.get_image_embeddings(x["pixel_values"])   # the slow part, only once
        self.seconds = time.time() - start

    def ask(self, points=None, signs=None, box=None, answers=3):
        """Clicks (1: this belongs to it, 0: this does not) or a box go in, masks and scores come out."""
        x = self.processor(self.picture, input_points=[[points]] if points else None,
                           input_labels=[[signs]] if signs else None, input_boxes=[[box]] if box else None,
                           return_tensors="pt")
        hints = {k: x[k] for k in ("input_points", "input_labels", "input_boxes") if k in x}
        start = time.time()
        out = self.model(image_embeddings=self.look, multimask_output=answers == 3, **hints)
        self.seconds = time.time() - start
        masks = self.processor.image_processor.post_process_masks(
            out.pred_masks, x["original_sizes"], x["reshaped_input_sizes"])[0][0]
        return masks.numpy(), out.iou_scores[0, 0].numpy()


def paint(picture, masks, points=(), signs=()):
    """Colours the masks, and draws the clicks: green belongs to it, red does not."""
    out = picture.astype(np.float32)
    for mask, colour in zip(masks, COLOURS * 9):
        out[mask] = .45 * out[mask] + .55 * np.array(colour)
    out = out.astype(np.uint8)
    for mask in masks:
        lines, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, lines, -1, (255, 255, 255), 2)
    for (x, y), sign in zip(points, signs):
        cv2.circle(out, (int(x), int(y)), 10, (255, 255, 255), -1)
        cv2.circle(out, (int(x), int(y)), 7, (60, 200, 60) if sign else (50, 50, 230), -1)
    return out


def everything(scissors, side=32, batch=64):
    """A click on every place of a grid. Keep the sure and steady masks, and throw away copies."""
    h, w = scissors.picture.shape[:2]
    grid = [[(x + .5) * w / side, (y + .5) * h / side] for y in range(side) for x in range(side)]
    found = []
    for i in range(0, len(grid), batch):
        x = scissors.processor(scissors.picture, input_points=[[[p] for p in grid[i:i + batch]]], return_tensors="pt")
        out = scissors.model(image_embeddings=scissors.look, input_points=x["input_points"], multimask_output=True)
        maps = scissors.processor.image_processor.post_process_masks(
            out.pred_masks, x["original_sizes"], x["reshaped_input_sizes"], binarize=False)[0].flatten(0, 1)
        steady = (maps > 1).sum((1, 2)) / (maps > -1).sum((1, 2)).clamp(min=1)    # does the edge stay in its place?
        good = (out.iou_scores[0].flatten() > .88) & (steady > .92)
        found += [(float(s), m.numpy()) for s, m in zip(out.iou_scores[0].flatten()[good], maps[good] > 0)]
    keep = []
    for score, mask in sorted(found, key=lambda f: -f[0]):
        if all((mask & k).sum() / (mask | k).sum() < .7 for k in keep):
            keep.append(mask)
    return len(grid), len(found), keep


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    photo = frames("parcels", 7, 7.1)[0]
    scissors = Scissors(photo)
    counts = {n: sum(p.numel() for p in m.parameters()) for n, m in scissors.model.named_children()}
    print({n: f"{c:,}" for n, c in counts.items()})
    print(f"looking at the picture, once: {scissors.seconds:.2f} s, {list(scissors.look.shape)}")
    label = [[700., 320.]]
    masks, scores = scissors.ask(label, [1])
    print(f"one click: {1000 * scissors.seconds:.0f} ms")
    for name, mask, score in zip(("whole", "part", "small part"), masks, scores):
        print(f"   {name:10s} score {score:.2f}   {mask.sum():6,} pixels")
        cv2.imwrite(str(OUT / f"click_{name.replace(' ', '_')}.jpg"), paint(photo, [mask], label, [1]))
    np.savez_compressed(OUT / "click.npz", masks=np.packbits(masks, axis=-1), scores=scores)

    more = [("belt", [[250., 370.]], [1]),                   # a second plus: more of it
            ("belt_plus", [[250., 370.], [950., 400.]], [1, 1]),
            ("belt_minus", [[950., 400.], [600., 500.]], [1, 0])]                # a minus: not this part
    for name, points, signs in more:
        mask, score = scissors.ask(points, signs, answers=1)
        print(f"{name:10s} {len(points)} click(s): score {score[0]:.2f}   {mask[0].sum():7,} pixels")
        cv2.imwrite(str(OUT / f"{name}.jpg"), paint(photo, mask, points, signs))
        np.savez_compressed(OUT / f"{name}.npz", masks=np.packbits(mask, axis=-1))
    large, score = scissors.ask([[950., 400.]], [1])         # before the minus: the largest of three answers
    print(f"belt_large 1 click(s): score {score[0]:.2f}   {large[0].sum():7,} pixels")
    np.savez_compressed(OUT / "belt_large.npz", masks=np.packbits(large[:1], axis=-1))
    mask, score = scissors.ask(box=[368., 271., 653., 434.], answers=1)
    np.savez_compressed(OUT / "box.npz", masks=np.packbits(mask, axis=-1))
    print(f"a box: score {score[0]:.2f}   {mask[0].sum():,} pixels")

    start = time.time()
    clicks, good, keep = everything(scissors)
    print(f"everything: {clicks} clicks, {3 * clicks} answers, {good} good ones, {len(keep)} different things, "
          f"{time.time() - start:.0f} s")
    cv2.imwrite(str(OUT / "everything.jpg"), paint(photo, sorted(keep, key=lambda m: -m.sum())))
    np.savez_compressed(OUT / "everything.npz", masks=np.packbits(np.array(keep), axis=-1))
