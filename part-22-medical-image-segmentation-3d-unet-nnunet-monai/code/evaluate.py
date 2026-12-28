"""Tests the networks on 50 patients that they have never seen: Dice, HD95, five networks together, and a warning light.

What it needs:   the weights from train.py
What to expect:  one line for every network, the ensemble, and how well the disagreement finds the bad answers
"""
import sys

import numpy as np
import torch
from monai.data import Dataset
from monai.inferers import sliding_window_inference
from monai.metrics import compute_dice, compute_hausdorff_distance
from monai.networks import one_hot

from hippocampus import DATA, NAMES, PATCH, lists, steps
from unet3d import UNet

torch.set_grad_enabled(False)


class Slices(torch.nn.Module):
    """Lets the flat network look at a block, one slice after the other."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        b, c, d, h, w = x.shape
        y = self.net(x.transpose(1, 2).reshape(b * d, c, h, w))
        return y.reshape(b, d, -1, h, w).transpose(1, 2)


def load(kind):
    """Builds the network and gives it the trained numbers."""
    net = UNet(dims=2 if kind == "flat" else 3)
    net.load_state_dict(torch.load(DATA / f"net_{kind}.pt", weights_only=True))
    return (Slices(net) if kind == "flat" else net).eval()


def certainty(net, x):
    """Moves the window over the scan, and gives the certainty of every name for every voxel."""
    y = sliding_window_inference(x, PATCH, 1, net, overlap=0.5, mode="gaussian")
    return y.softmax(1)


def judge(p, y):
    """Dice and HD95 (in millimetres) for the front part and the back part, together as a mean."""
    a, t = one_hot(p.argmax(1, keepdim=True), 3), one_hot(y, 3)
    d = compute_dice(a, t, include_background=False)
    h = compute_hausdorff_distance(a, t, include_background=False, percentile=95)
    return d[0].tolist() + h[0].tolist()


if __name__ == "__main__":
    data = Dataset(lists()[1], steps(False))
    scans = [(r["image"].as_tensor()[None], r["label"].as_tensor()[None]) for r in data]
    folds = [f"fold{i}" for i in range(5)]
    print(f"{len(scans)} patients                 Dice {NAMES[1]}   {NAMES[2]}   mean     HD95")
    every = {}
    for kind in folds + ["flat", "only_ce"]:
        net = load(kind)
        every[kind] = [certainty(net, x) for x, _ in scans]
    every["five together"] = [sum(every[f][i] for f in folds) / 5 for i in range(len(scans))]
    score = {}
    for kind, P in every.items():
        s = score[kind] = np.array([judge(p, y) for p, (_, y) in zip(P, scans)])
        print(f"   {kind:22s}{s[:, 0].mean():14.3f} {s[:, 1].mean():11.3f} {s[:, :2].mean():9.3f} "
              f"{s[:, 2:].mean():7.2f} mm")
    # the warning light: how much do the five networks agree with each other?
    agree = []
    for i in range(len(scans)):
        masks = [one_hot(every[f][i].argmax(1, keepdim=True), 3) for f in folds]
        pairs = [compute_dice(masks[a], masks[b], include_background=False).mean().item()
                 for a in range(5) for b in range(a)]
        agree.append(np.mean(pairs))
    agree, real = np.array(agree), score["five together"][:, :2].mean(1)
    rank = lambda v: v.argsort().argsort()
    print(f"agreement of the five and real Dice: rank correlation {np.corrcoef(rank(agree), rank(real))[0, 1]:.2f}")
    first = agree.argsort()[:10]
    print(f"the 10 patients with the lowest agreement: Dice {real[first].mean():.3f}, the other 40: "
          f"{np.delete(real, first).mean():.3f}")
    print(f"the worst patient: Dice {real.min():.3f}, place {1 + rank(agree)[real.argmin()]} of 50 on the warning list")
    if "save" in sys.argv:
        k = [int(real.argmin()), int(real.argsort()[25]), int(real.argmax())]        # worst, middle, best
        np.savez_compressed(DATA / "results/hippocampus.npz", agree=agree, real=real, which=k,
                            **{f"scan{j}": scans[i][0][0, 0].numpy().astype(np.float16) for j, i in enumerate(k)},
                            **{f"truth{j}": scans[i][1][0, 0].numpy().astype(np.uint8) for j, i in enumerate(k)},
                            **{f"{f}_{j}": every[f][i][0].numpy().astype(np.float16) for j, i in enumerate(k)
                               for f in every})
