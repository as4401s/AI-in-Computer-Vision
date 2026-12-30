"""quality.py : how good are the invented pictures? Three questions.

  1. FID     are the invented pictures, all together, like the real ones? (a small version, with the features of our own network)
  2. school  a network learns only from invented pictures. Does it know real ones?
  3. copies  is an invented picture only a copy of a picture from the training?

The real FID uses the network Inception and at least 10,000 pictures. So never compare our numbers with the numbers of a paper.

What it needs:   torch, numpy, scipy, data/out/small.pt or data/out/blood.pt
What to expect:  10 to 20 minutes for each of them

  python quality.py small
  python quality.py blood
"""
import sys

import numpy as np
import torch
from scipy.linalg import sqrtm
from torch import nn

from diffusion import ddim, ddpm
from paint import load as network
from paint import sheet
from pictures import DATA, load


def small_net(colours, labels):
    """A small network that names pictures. The 64 numbers before the last layer are our features."""
    c = lambda a, b: nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(c(colours, 32), c(32, 64), nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.2), nn.Linear(64, labels))


def teach(x, y, labels, steps=1500):
    net = small_net(x.shape[1], labels)
    opt = torch.optim.AdamW(net.parameters(), 3e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for _ in range(steps):
        i = torch.randint(0, len(x), (128,))
        z = x[i] + .05 * torch.randn_like(x[i])
        mistake = nn.functional.cross_entropy(net(z), y[i])
        opt.zero_grad(), mistake.backward(), opt.step(), plan.step()
    return net.eval()


@torch.no_grad()
def features(net, x):
    return torch.cat([net[:-2](q) for q in x.split(500)]).numpy()


@torch.no_grad()
def right(net, x, y):
    return (torch.cat([net(q).argmax(1) for q in x.split(500)]) == y).float().mean().item()


def fid(a, b):
    """The distance of the two middles, and the difference of the two spreads: |m1 - m2|^2 + trace(C1 + C2 - 2 (C1 C2)^(1/2))"""
    m1, m2, c1, c2 = a.mean(0), b.mean(0), np.cov(a.T), np.cov(b.T)
    return float(((m1 - m2) ** 2).sum() + np.trace(c1 + c2 - 2 * sqrtm(c1 @ c2).real))


if __name__ == "__main__":
    what, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    torch.manual_seed(0)
    x, y = load(what)
    tx, ty = load(what, "test")
    kinds, shape = int(y.max()) + 1, x.shape[1:]
    eye = teach(x, y, kinds)
    print(f"{what}: the network that gives us the features names {right(eye, tx, ty):.1%} of the real test pictures correctly", flush=True)
    net, label = network(what), y[torch.randint(0, len(y), (n,))]          # as many of every kind as in the training
    order = torch.randperm(len(tx))
    real = features(eye, tx[order[:len(tx) // 2]])
    print(f"FID, small version. Real pictures against other real pictures: {fid(real, features(eye, tx[order[len(tx) // 2:]])):.2f}", flush=True)
    print(f"  only noise: {fid(real, features(eye, torch.randn(n, *shape).clamp(-1, 1))):.1f}", flush=True)
    made = {}
    for name, steps, w in (("DDIM, 5 steps", 5, 1.), ("DDIM, 10 steps", 10, 1.), ("DDIM, 50 steps", 50, 1.), ("DDIM, 50 steps, guidance 3", 50, 3.)):
        made[name] = torch.cat([ddim(net, (len(q), *shape), steps, q, w) for q in label.split(500)]).clamp(-1, 1)
        print(f"  {name}: {fid(real, features(eye, made[name])):.2f}", flush=True)
    new = made["DDIM, 50 steps"]
    torch.save((new[:2000].half(), label[:2000]), DATA / "out" / f"{what}_new.pt")
    pupil = teach(new, label, kinds)
    print(f"school: a network that saw only {n:,} invented pictures names {right(pupil, tx, ty):.1%} of the real test pictures correctly", flush=True)
    same = teach(*[q[torch.randperm(len(x), generator=torch.Generator().manual_seed(1))[:n]] for q in (x, y)], kinds)
    print(f"        a network that saw {n:,} real pictures: {right(same, tx, ty):.1%}", flush=True)
    flat = lambda q: q.reshape(len(q), -1)
    near = torch.cat([torch.cdist(flat(q), flat(x)).min(1).values for q in new[:1000].split(100)])
    near_real = torch.cat([torch.cdist(flat(q), flat(x)).min(1).values for q in tx[order[:1000]].split(100)])
    print(f"copies: the way to the nearest training picture is {near.median():.2f} for invented and {near_real.median():.2f} for new real pictures (in the middle)")
    who = torch.cat([torch.cdist(flat(q), flat(x)).argmin(1) for q in new[:10].split(10)])
    sheet(torch.cat([new[:10], x[who]]), 10, f"{what}_nearest.png")
