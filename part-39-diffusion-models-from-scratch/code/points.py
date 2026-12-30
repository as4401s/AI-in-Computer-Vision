"""points.py : a diffusion model for points on a sheet of paper. Every "picture" is only one point with two numbers.

The points of the training lie on a smiling face. We cover them with noise, and a small network learns to see the noise.
Then we start with points that lie anywhere, and the network brings them home, step by step.

What it needs:   torch, numpy, matplotlib for the pictures
What to expect:  one to two minutes, data/out/points.png and data/out/points.npz
"""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from diffusion import T, alpha, bar, beta, ddim, ddpm, loss, noisy
from unet import clock

OUT = Path(__file__).resolve().parents[1] / "data" / "out"


def face(n):
    """n points on a smiling face: the outline, two eyes and a mouth."""
    part = torch.multinomial(torch.tensor([.5, .12, .12, .26]), n, replacement=True)
    w = torch.rand(n) * 2 * math.pi
    r = torch.rand(n).sqrt() * .16
    m = math.pi * (1.17 + .66 * torch.rand(n))
    x = torch.stack([torch.cos(w), r * torch.cos(w) - .38, r * torch.cos(w) + .38, .6 * torch.cos(m)], 1)
    y = torch.stack([torch.sin(w), r * torch.sin(w) + .32, r * torch.sin(w) + .32, .6 * torch.sin(m)], 1)
    p = torch.stack([x.gather(1, part[:, None])[:, 0], y.gather(1, part[:, None])[:, 0]], 1)
    return 1.4 * (p + .02 * torch.randn(n, 2))


class Net(nn.Module):
    """The place and the step go in, the noise comes out."""

    def __init__(self, n=160):
        super().__init__()
        self.first = nn.Linear(2 + 64, n)
        self.more = nn.ModuleList([nn.Sequential(nn.LayerNorm(n), nn.Linear(n, n), nn.SiLU(), nn.Linear(n, n)) for _ in range(4)])
        self.end = nn.Linear(n, 2)

    def forward(self, x, t, label=None):
        h = self.first(torch.cat([3 * x, clock(t)], 1))
        for layer in self.more:
            h = h + layer(h)
        return self.end(h)


if __name__ == "__main__":
    torch.manual_seed(0)
    net, steps = Net(), 8000
    opt = torch.optim.AdamW(net.parameters(), 2e-3)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    print(f"{sum(p.numel() for p in net.parameters()):,} learned numbers")
    log = []
    for step in range(1, steps + 1):
        mistake = loss(net, face(1024))
        opt.zero_grad(), mistake.backward(), opt.step(), plan.step()
        log.append(mistake.item())
        if step % 1000 == 0:
            print(f"step {step}   mistake {np.mean(log[-1000:]):.3f}", flush=True)
    net.eval()

    def far(p):
        """How far are the points from the face? The mean way to the nearest of 20,000 points of the face."""
        return torch.cdist(p, face(20000)).min(1).values.mean().item()

    torch.manual_seed(1)
    small, big = [], []
    a = ddpm(net, (3000, 2), keep=small)
    torch.manual_seed(1)
    b = ddim(net, (3000, 2), 50, keep=big)
    start = torch.randn(3000, 2)
    print(f"mean way to the face: {far(start):.3f} at the start, {far(a):.3f} after DDPM with {T} steps, {far(b):.3f} after DDIM with 50 steps")
    torch.manual_seed(1)
    x = torch.randn(3000, 2)                                              # and what if we forget the new noise in every step?
    with torch.no_grad():
        for i in reversed(range(T)):
            x = (x - beta[i] / (1 - bar[i]).sqrt() * net(x, torch.full((3000,), i))) / alpha[i].sqrt()
    print(f"spread of the points: face {face(20000).std(0).mean():.2f}, DDPM {a.std(0).mean():.2f}, without new noise {x.std(0).mean():.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    keep = np.stack([s.numpy() for s in small])[::-1]                      # keep[t] = the points before step t is cleaned
    np.savez_compressed(OUT / "points.npz", ddpm=keep.astype(np.float16), ddim=np.stack([s[1].numpy() for s in big]).astype(np.float16), still=x.numpy(), face=face(3000).numpy())
    torch.save({k: v.half() for k, v in net.state_dict().items()}, OUT / "points.pt")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(2, 5, figsize=(15, 6))
    p0, e = face(3000), torch.randn(3000, 2)
    for k, t in enumerate((0, 50, 200, 500, 999)):
        q = noisy(p0, torch.full((3000,), t), e)
        ax[0, k].scatter(*q.T, s=1), ax[0, k].set_title(f"covered with noise, step {t}")
    for k, i in enumerate((999, 500, 200, 50, 0)):
        ax[1, k].scatter(*keep[i].T, s=1), ax[1, k].set_title(f"cleaned, step {i}")
    for q in ax.flat:
        q.set_xlim(-3, 3), q.set_ylim(-3, 3), q.set_aspect("equal"), q.axis("off")
    plt.tight_layout(), plt.savefig(OUT / "points.png", dpi=80)
