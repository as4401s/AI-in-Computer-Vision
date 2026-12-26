"""The most important blocks of modern YOLO backbones, written in plain PyTorch.

What it does:    builds C2f, C3k2 and SPPF from small convolutions, and compares them with the finished blocks of ultralytics
What it needs:   torch, ultralytics (only for the comparison)
What to expect:  shapes, parameters, and "same size as in the package: True"
"""
import torch
from torch import nn


class Conv(nn.Sequential):
    """A convolution, batch normalization, and the smooth activation SiLU."""
    def __init__(self, a, b, k=1, s=1):
        super().__init__(nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Bottleneck(nn.Module):
    """Two convolutions, and a shortcut around both of them. 'inside' is the number of channels between them."""
    def __init__(self, c, inside):
        super().__init__()
        self.one, self.two = Conv(c, inside, 3), Conv(inside, c, 3)

    def forward(self, x):
        return x + self.two(self.one(x))


class C2f(nn.Module):
    """Split the channels: one half waits, the other half goes through n bottlenecks. Everything is kept and mixed at the end."""
    def __init__(self, a, b, n=2, inside=1.0):
        super().__init__()
        half = b // 2
        self.first = Conv(a, b)
        self.steps = nn.ModuleList(Bottleneck(half, int(half * inside)) for _ in range(n))
        self.last = Conv((2 + n) * half, b)

    def forward(self, x):
        parts = list(self.first(x).chunk(2, dim=1))             # two halves
        for step in self.steps:
            parts.append(step(parts[-1]))                       # keep the result of every step
        return self.last(torch.cat(parts, dim=1))               # put all parts together, and mix


class SPPF(nn.Module):
    """Look at a larger and larger neighbourhood, with three times the same maximum over 5 x 5 places."""
    def __init__(self, a, b):
        super().__init__()
        self.first, self.last = Conv(a, a // 2), Conv(a * 2, b)
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)

    def forward(self, x):
        parts = [self.first(x)]
        for _ in range(3):
            parts.append(self.pool(parts[-1]))
        return self.last(torch.cat(parts, dim=1))


if __name__ == "__main__":
    from ultralytics.nn.modules import block as finished
    count = lambda m: sum(p.numel() for p in m.parameters())
    x = torch.zeros(1, 128, 40, 40)
    plain = nn.Sequential(Bottleneck(128, 128), Bottleneck(128, 128))
    ours = {"two bottlenecks": (plain, None),
            "C2f": (C2f(128, 128), finished.C2f(128, 128, 2, True)),
            "C3k2": (C2f(128, 128, inside=.5), finished.C3k2(128, 128, 2, False)),      # the same plan, thinner steps
            "SPPF": (SPPF(128, 128), finished.SPPF(128, 128, 5))}
    for name, (mine, theirs) in ours.items():
        same = "" if theirs is None else f"   same size as in the package: {count(mine) == count(theirs)}"
        print(f"{name:16s} {list(x.shape[1:])} -> {list(mine(x).shape[1:])} {count(mine):9,d} parameters{same}")
