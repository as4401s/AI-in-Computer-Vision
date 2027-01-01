"""
The small networks of our drone. The car finder is from Video 52, the cutter is new.

All of them have the same idea: the picture gets smaller and smaller (so the network sees the surroundings), and then bigger
again (so it knows exactly where). At the end there is one number for every place: "is the middle of a car here?"
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def block(a, b, step=1):
    """One layer: look at 3 x 3 pixels, keep the numbers calm, throw away what is below zero."""
    return nn.Sequential(nn.Conv2d(a, b, 3, step, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


def bigger(x):
    return F.interpolate(x, scale_factor=2, mode="bilinear")


class Net(nn.Module):
    """About 800,000 numbers. Finds cars (3 colours in, 5 numbers out) or the landing pad (3 in, 4 out)."""

    def __init__(s, colours=3, out=4, c=16):
        super().__init__()
        s.a = nn.Sequential(block(colours, c, 2), block(c, c))
        s.b = nn.Sequential(block(c, 2 * c, 2), block(2 * c, 2 * c))
        s.c = nn.Sequential(block(2 * c, 4 * c, 2), block(4 * c, 4 * c))
        s.d = nn.Sequential(block(4 * c, 6 * c, 2), block(6 * c, 6 * c))
        s.e = nn.Sequential(block(6 * c, 8 * c, 2), block(8 * c, 8 * c))
        s.u0, s.u1, s.u2 = block(14 * c, 6 * c), block(10 * c, 4 * c), block(6 * c, 3 * c)
        s.o = nn.Conv2d(3 * c, out, 1)

    def forward(s, x):
        a = s.a(x); b = s.b(a); c = s.c(b); d = s.d(c); e = s.e(d)          # smaller and smaller
        u = s.u0(torch.cat([bigger(e), d], 1))                              # and bigger again, with what we saw before
        u = s.u1(torch.cat([bigger(u), c], 1))
        u = s.u2(torch.cat([bigger(u), b], 1))
        return s.o(u)


class Cutter(nn.Module):
    """About 200,000 numbers. Gets a small picture of one car, 96 x 96 pixels, and says for every pixel: does it belong to this car?"""

    def __init__(s, c=16):
        super().__init__()
        s.a, s.b = block(3, c), nn.Sequential(block(c, 2 * c, 2), block(2 * c, 2 * c))
        s.c, s.d = nn.Sequential(block(2 * c, 3 * c, 2), block(3 * c, 3 * c)), nn.Sequential(block(3 * c, 4 * c, 2), block(4 * c, 4 * c))
        s.u0, s.u1, s.u2, s.o = block(7 * c, 3 * c), block(5 * c, 2 * c), block(3 * c, c), nn.Conv2d(c, 1, 1)

    def forward(s, x):
        a = s.a(x); b = s.b(a); c = s.c(b); d = s.d(c)
        u = s.u0(torch.cat([bigger(d), c], 1))
        u = s.u1(torch.cat([bigger(u), b], 1))
        return s.o(s.u2(torch.cat([bigger(u), a], 1)))


def load(net, name):
    """The trained numbers out of the folder data/."""
    w = torch.load(os.path.join(DATA, name), map_location="cpu")
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in w.items()})
    return net.eval()


def size(net):
    return sum(p.numel() for p in net.parameters())


def hills(score, threshold, step=4, around=9):
    """The tops of all hills in a map of scores: (score, x, y) in pixels of the picture."""
    p = score.sigmoid()
    top = F.max_pool2d(p[None, None], around, 1, around // 2)[0, 0]
    ys, xs = torch.where((p == top) & (p > threshold))
    return [(float(p[y, x]), int(x), int(y)) for y, x in zip(ys, xs)]


def to_tensor(picture):
    """A colour picture from OpenCV -> what the network wants."""
    return torch.tensor(picture.astype(np.float32).transpose(2, 0, 1)[None] / 255 - .45, dtype=torch.float32)
