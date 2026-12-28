"""Trains the small U-Net on photos of cell nuclei, three times: normal, without short cuts, and with heavy gaps.

What it needs:   torch, numpy, opencv-python; 80 MB of photos (BBBC039, public domain) are fetched in the first run
What to expect:  about ten minutes for each network on a laptop or desktop with Python
"""
import pathlib
import sys
import time

import numpy as np
import torch

import cells
from unet import UNet

HERE = pathlib.Path(__file__).resolve().parent.parent / "data"
KINDS = {"normal": (True, 1), "no_short_cuts": (False, 1), "heavy_gaps": (True, 20)}


def train(kind, steps=600):
    """Shows the network small crops, compares, and corrects its numbers a little: 600 times."""
    skip, heavy = KINDS[kind]
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    photos, ids = cells.load("training")
    lines = np.array([cells.gaps(t) for t in ids])
    target = (ids > 0) & ~lines                                    # 1 = nucleus, 0 = background or gap
    weight = np.where(lines, float(heavy), 1.0)                    # a mistake in a gap costs more
    net = UNet(2, skip=skip).train()
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, steps)
    start = time.time()
    for step in range(steps):
        n, y, x = rng.integers(100, size=8), rng.integers(257, size=8), rng.integers(433, size=8)
        cut = lambda a: torch.tensor(np.stack([a[i, r:r + 256, c:c + 256] for i, r, c in zip(n, y, x)]))
        out = net(cut(photos)[:, None])
        loss = torch.nn.functional.cross_entropy(out, cut(target).long(), reduction="none")
        loss = (loss * cut(weight).float()).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"{kind}  step {step:4d}  loss {loss.item():.3f}  {time.time() - start:4.0f} s", flush=True)
    torch.save(net.state_dict(), HERE / f"unet_{kind}.pt")


if __name__ == "__main__":
    for kind in sys.argv[1:] or KINDS:
        train(kind)
