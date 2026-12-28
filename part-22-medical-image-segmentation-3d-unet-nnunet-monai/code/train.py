"""Trains the small 3D U-Net five times (five folds, as in nnU-Net), and two other networks for a comparison.

What it needs:   torch, monai, and the scans (hippocampus.py fetches them)
What to expect:  about ten minutes for each network on a laptop or desktop with Python; the weights go to data/
"""
import sys
import time

import torch
from monai.data import CacheDataset, DataLoader, list_data_collate
from monai.losses import DiceCELoss
from monai.utils import set_determinism

from hippocampus import DATA, lists, steps
from unet3d import UNet

KINDS = ["fold0", "fold1", "fold2", "fold3", "fold4", "flat", "only_ce"]


def train(kind, rounds=600):
    """Shows the network random blocks, compares with the expert, and corrects its numbers a little."""
    set_determinism(0)
    flat = kind == "flat"
    fold = int(kind[4:]) if kind.startswith("fold") else 0
    patients = [r for i, r in enumerate(lists()[0]) if i % 5 != fold]        # one fifth stays outside
    data = DataLoader(CacheDataset(patients, steps(True), progress=False), batch_size=1, shuffle=True,
                      collate_fn=list_data_collate, drop_last=True)
    net = UNet(dims=2 if flat else 3)
    loss_of = DiceCELoss(to_onehot_y=True, softmax=True, include_background=False,
                         lambda_dice=0 if kind == "only_ce" else 1, lambda_ce=1)
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.PolynomialLR(opt, rounds, power=0.9)     # smaller and smaller steps
    t0, mean, n = time.time(), 0, 0
    while n < rounds:
        for batch in data:
            x, y = batch["image"].as_tensor(), batch["label"].as_tensor()
            if flat:                                         # the 2D network gets the slices one by one
                x, y = [v.transpose(1, 2).flatten(0, 1) for v in (x, y)]
            loss = loss_of(net(x), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 12)
            opt.step()
            plan.step()
            n, mean = n + 1, .95 * mean + .05 * loss.item()
            if n % 100 == 0:
                print(f"{kind:8s} step {n:4d}  loss {mean:.3f}  {time.time() - t0:4.0f} s", flush=True)
            if n == rounds:
                break
    torch.save(net.state_dict(), DATA / f"net_{kind}.pt")


if __name__ == "__main__":
    for kind in sys.argv[1:] or KINDS:
        if not (DATA / f"net_{kind}.pt").exists():
            train(kind)
