"""two_futures.py : a ball falls on a peg. It goes left, or it goes right. What does a network paint?

  python two_futures.py        about one minute; writes data/out/two_futures.png

First, the numbers of the video. Then a small network that paints the last picture, and learns with the squared mistake.
What it needs:   torch, numpy, pillow
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

OUT = Path(__file__).resolve().parent.parent / "data/out"
yy, xx = np.meshgrid((np.arange(48) + 0.5) / 48, (np.arange(48) + 0.5) / 48, indexing="ij")


def by_hand():
    """one pixel on the left side. The ball is there (1) or not (0), and both happen equally often"""
    for guess in (0.0, 0.5, 1.0):
        mistake = ((guess - 1) ** 2 + (guess - 0) ** 2) / 2
        print(f"the network paints {guess:.1f}: the mean squared mistake is ({(guess - 1) ** 2:.2f} + {guess ** 2:.2f}) / 2 = {mistake:.3f}")


def picture(x, y):
    """a grey peg in the middle, and an orange ball at (x, y)"""
    p = np.full((48, 48, 3), 0.08)
    peg = np.clip((0.06 - np.hypot(xx - 0.5, yy - 0.55)) * 48 + 0.5, 0, 1)[..., None]
    ball = np.clip((0.09 - np.hypot(xx - x, yy - y)) * 48 + 0.5, 0, 1)[..., None]
    p = p * (1 - peg) + peg * 0.6
    return (p * (1 - ball) + ball * np.array([0.98, 0.55, 0.15])).astype(np.float32)


if __name__ == "__main__":
    from PIL import Image
    by_hand()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    net = nn.Sequential(nn.Flatten(), nn.Linear(48 * 48 * 3, 256), nn.ReLU(), nn.Linear(256, 48 * 48 * 3), nn.Sigmoid())
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for i in range(800):
        side = rng.integers(0, 2, 32) * 2 - 1                                  # left or right: like a coin
        jump = rng.uniform(-0.01, 0.01, 32)
        before = torch.from_numpy(np.stack([picture(0.5 + j, 0.2) for j in jump]))
        after = torch.from_numpy(np.stack([picture(0.5 + 0.25 * s, 0.82) for s in side]))
        loss = (net(before).view_as(after) - after).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    painted = net(torch.from_numpy(picture(0.5, 0.2)[None])).view(48, 48, 3).detach().numpy()
    left, right = painted[int(0.82 * 48), int(0.25 * 48), 0], painted[int(0.82 * 48), int(0.75 * 48), 0]
    print(f"the trained network: red in the middle of the left ball {left:.2f}, of the right ball {right:.2f}. A real ball has 0.98, and an empty place 0.08")
    OUT.mkdir(parents=True, exist_ok=True)
    row = np.hstack([picture(0.5, 0.2), picture(0.25, 0.82), picture(0.75, 0.82), painted])
    Image.fromarray((row * 255).astype(np.uint8)).resize((1536, 384), 0).save(OUT / "two_futures.png")
