"""straight.py : curved or straight? Two small networks learn the same smiling face, one with the curved way of DDPM, one with straight lines.

Every "picture" is only one point. We count how far the points are from the face after 1, 2, 4, ... steps.

What it needs:   torch, numpy
What to expect:  three to four minutes, data/out/straight.npz (all ways, for a drawing)
"""
import math

import numpy as np
import torch
from torch import nn

from pictures import DATA

T = 1000
bar = torch.cumprod(1 - torch.linspace(1e-4, .02, T), 0)                   # the noise schedule of part 39


def face(n):
    """Random points on a smiling face: a circle, two eyes and a mouth."""
    k, a = torch.rand(n), 2 * math.pi * torch.rand(n)
    circle = torch.stack([1.6 * a.cos(), 1.6 * a.sin()], 1)
    eye = torch.stack([torch.where(torch.rand(n) < .5, -.6, .6) + .12 * torch.randn(n), .55 + .12 * torch.randn(n)], 1)
    m = math.pi * (1.15 + .7 * torch.rand(n))
    mouth = torch.stack([1.0 * m.cos(), -.05 + .9 * m.sin()], 1)
    x = torch.where((k < .5)[:, None], circle, torch.where((k < .75)[:, None], eye, mouth))
    return x + .02 * torch.randn(n, 2)


class Net(nn.Module):
    """A small network: two numbers for the point, 64 for the time."""
    def __init__(self, n=256):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2 + 64, n), nn.SiLU(), nn.Linear(n, n), nn.SiLU(), nn.Linear(n, n), nn.SiLU(), nn.Linear(n, 2))

    def forward(self, x, t):
        a = 1000 * t[:, None] * torch.exp(-math.log(10000) * torch.arange(32) / 32)
        return self.f(torch.cat([x, a.sin(), a.cos()], 1))


def teach(straight, steps=8000):
    torch.manual_seed(0)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(steps):
        x1, noise = face(512), torch.randn(512, 2)
        if straight:
            t = torch.rand(512)
            x, goal = (1 - t[:, None]) * noise + t[:, None] * x1, x1 - noise          # the way
        else:
            i = torch.randint(0, T, (512,))
            b, t = bar[i][:, None], i / T
            x, goal = b.sqrt() * x1 + (1 - b).sqrt() * noise, noise                   # the noise
        mistake = ((net(x, t) - goal) ** 2).mean()
        opt.zero_grad(), mistake.backward(), opt.step(), plan.step()
    return net.eval()


@torch.no_grad()
def walk(net, straight, x, steps):
    """From noise to the face. Returns all places on the way."""
    keep, n = [x.clone()], len(x)
    if straight:
        for i in range(steps):
            x = x + net(x, torch.full((n,), i / steps)) / steps
            keep.append(x.clone())
    else:                                                                             # DDIM
        times = torch.linspace(T - 1, 0, steps + 1)[:steps].long().tolist() + [-1] if steps > 1 else [T - 1, -1]
        for i, j in zip(times[:-1], times[1:]):
            e = net(x, torch.full((n,), i / T))
            x0 = (x - (1 - bar[i]).sqrt() * e) / bar[i].sqrt()
            b = bar[j] if j >= 0 else torch.tensor(1.)
            x = b.sqrt() * x0 + (1 - b).sqrt() * e
            keep.append(x.clone())
    return torch.stack(keep)


if __name__ == "__main__":
    curved, line = teach(False), teach(True)
    torch.manual_seed(1)
    x, goal = torch.randn(2000, 2), face(20000)
    far = lambda q: torch.cdist(q, goal).min(1).values.mean().item()
    print("the mean way to the face, in the middle a point has the size 0.02:")
    print("steps       ", "".join(f"{n:8d}" for n in (1, 2, 4, 8, 16, 50)))
    for name, net, s in (("curved", curved, False), ("straight", line, True)):
        print(f"{name:12s}", "".join(f"{far(walk(net, s, x, n)[-1]):8.3f}" for n in (1, 2, 4, 8, 16, 50)))
    a, b = walk(curved, False, x, 200), walk(line, True, x, 200)
    (DATA / "out").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DATA / "out" / "straight.npz", curved=a.numpy().astype(np.float16), straight=b.numpy().astype(np.float16), face=goal[:3000].numpy().astype(np.float16),
                        **{f"{k}{n}": walk(net, s, x, n).numpy().astype(np.float16) for k, net, s in (("curved", curved, False), ("straight", line, True)) for n in (1, 2, 4, 8, 16)})
