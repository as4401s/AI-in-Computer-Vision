"""Tests the three U-Nets on 50 photos that they have never seen: overlap, counting, and panoptic quality.

What it needs:   the weights from train_unet.py
What to expect:  one line for every network, and data/results/nuclei.jpg
"""
import cv2
import numpy as np
import torch

import cells
from panoptic_quality import pq
from train_unet import HERE, KINDS
from unet import UNet

torch.set_grad_enabled(False)


def look(net, photo):
    """The photo goes in, a yes/no map comes out: nucleus or background."""
    return net(torch.tensor(photo[None, None])).argmax(1)[0].numpy() == 1


if __name__ == "__main__":
    photos, ids = cells.load("test")
    real = sum(len(np.unique(t)) - 1 for t in ids)
    print(f"{len(photos)} photos, {real:,} real nuclei")
    rows = []
    for kind, (skip, _) in KINDS.items():
        net = UNet(2, skip=skip).eval()
        net.load_state_dict(torch.load(HERE / f"unet_{kind}.pt"))
        both = either = found = 0
        score = []
        for photo, truth in zip(photos, ids):
            mask = look(net, photo)
            both += (mask & (truth > 0)).sum()
            either += (mask | (truth > 0)).sum()
            one = cells.count(mask)
            found += one.max()
            score.append(pq(truth, one))
        q, sq, rq, tp, fp, fn = np.array(score).T
        SQ, RQ = (sq * tp).sum() / tp.sum(), tp.sum() / (tp.sum() + fp.sum() / 2 + fn.sum() / 2)
        print(f"{kind:14s} IoU {both / either:.3f}   {found:5,.0f} areas   SQ {SQ:.3f}  RQ {RQ:.3f}  PQ {SQ * RQ:.3f}")
        rows.append(look(net, photos[2]))
    grey = np.dstack([photos[2] * 255] * 3).astype(np.uint8)
    show = [grey]
    for mask in rows:
        one, colour = cells.count(mask), np.random.default_rng(1).integers(60, 255, (400, 3))
        show.append(np.where(one[..., None] > 0, colour[one], 0).astype(np.uint8))
    (HERE / "results").mkdir(exist_ok=True)
    cv2.imwrite(str(HERE / "results" / "nuclei.jpg"), np.vstack([np.hstack(show[:2]), np.hstack(show[2:])]))
