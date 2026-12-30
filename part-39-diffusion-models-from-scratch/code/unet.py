"""unet.py : a small denoising U-Net. A noisy picture and the step go in, the noise comes out.

  down   28 x 28 -> 14 x 14 -> 7 x 7      the pictures get smaller, and the network sees more and more of the whole
  middle  7 x 7                           attention: every place looks at every other place
  up      7 x 7 -> 14 x 14 -> 28 x 28     and back to the full size, with the fine details from the way down (skip connections)

The step t goes into every block. So the network knows how much noise to expect.

What it needs:   torch
What to expect:  python unet.py prints the shape after every layer
"""
import math

import torch
from torch import nn


def clock(t, n=64):
    """The step as 64 numbers: slow and fast waves, like the hands of a clock."""
    speed = torch.exp(-math.log(10000) * torch.arange(n // 2) / (n // 2))
    w = t[:, None].float() * speed[None]
    return torch.cat([w.sin(), w.cos()], 1)


class Block(nn.Module):
    """Two convolutions. In between, the step is added to every channel."""

    def __init__(self, a, b, time=128):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(8, a), nn.SiLU(), nn.Conv2d(a, b, 3, padding=1))
        self.time = nn.Linear(time, b)
        self.second = nn.Sequential(nn.GroupNorm(8, b), nn.SiLU(), nn.Conv2d(b, b, 3, padding=1))
        self.around = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x, t):
        h = self.first(x) + self.time(t)[:, :, None, None]
        return self.around(x) + self.second(h)


class Attention(nn.Module):
    """Every place asks all other places."""

    def __init__(self, n, heads=4):
        super().__init__()
        self.norm, self.heads = nn.GroupNorm(8, n), heads
        self.ask, self.out = nn.Conv2d(n, 3 * n, 1), nn.Conv2d(n, n, 1)

    def forward(self, x):
        B, n, H, W = x.shape
        q, k, v = self.ask(self.norm(x)).reshape(B, 3, self.heads, n // self.heads, H * W).transpose(3, 4).unbind(1)
        y = nn.functional.scaled_dot_product_attention(q, k, v)
        return x + self.out(y.transpose(2, 3).reshape(B, n, H, W))


class UNet(nn.Module):
    def __init__(self, colours=1, n=32, labels=10, time=128):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(64, time), nn.SiLU(), nn.Linear(time, time), nn.SiLU())
        self.label = nn.Embedding(labels + 1, time)                       # number 10 means: no label
        self.none = labels
        self.start = nn.Conv2d(colours, n, 3, padding=1)
        self.d1, self.d2, self.d3 = Block(n, n), Block(n, 2 * n), Block(2 * n, 4 * n)
        self.smaller = nn.AvgPool2d(2)
        self.m1, self.look, self.m2 = Block(4 * n, 4 * n), Attention(4 * n), Block(4 * n, 4 * n)
        self.u3, self.u2, self.u1 = Block(8 * n, 2 * n), Block(4 * n, n), Block(2 * n, n)
        self.larger = nn.Upsample(scale_factor=2, mode="nearest")
        self.end = nn.Sequential(nn.GroupNorm(8, n), nn.SiLU(), nn.Conv2d(n, colours, 3, padding=1))

    def forward(self, x, t, label=None, tell=None):
        say = tell or (lambda *a: None)
        c = self.time(clock(t))
        c = c + self.label(torch.full_like(t, self.none) if label is None else label)
        a = self.start(x)
        a = self.d1(a, c)
        say("down 1", a)
        b = self.d2(self.smaller(a), c)
        say("down 2", b)
        d = self.d3(self.smaller(b), c)
        say("down 3", d)
        m = self.m2(self.look(self.m1(d, c)), c)
        say("middle, with attention", m)
        y = self.u3(torch.cat([m, d], 1), c)
        say("up 3, with the skip from down 3", y)
        y = self.u2(torch.cat([self.larger(y), b], 1), c)
        say("up 2, with the skip from down 2", y)
        y = self.u1(torch.cat([self.larger(y), a], 1), c)
        say("up 1, with the skip from down 1", y)
        return self.end(y)


def count(net):
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    net = UNet()
    x, t = torch.randn(1, 1, 28, 28), torch.tensor([500])
    print("the noisy picture                 ", tuple(x.shape))
    print("the step 500 as numbers           ", tuple(clock(t).shape))
    e = net(x, t, tell=lambda name, y: print(f"{name:34s}", tuple(y.shape)))
    print("the noise, as large as the picture", tuple(e.shape))
    print(f"learned numbers: {count(net):,}")
