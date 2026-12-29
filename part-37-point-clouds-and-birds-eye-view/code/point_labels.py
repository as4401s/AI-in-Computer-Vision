"""point_labels.py : what is every point? Three small networks: every point alone, with its neighbours, and with one long line.

  alone       the same small network for every point (the first half of PointNet, Qi and others, 2017)
  neighbours  groups around chosen centres, and the largest numbers of every group (the idea of PointNet++, 2017)
  line        points sorted along the Z-order line, attention inside of pieces (the idea of Point Transformer V3, 2024)

What it needs:   torch, numpy, scipy, and the samples of prepare_points.py
What to expect:  10 to 30 minutes for every network on a laptop or desktop with Python

  python prepare_points.py
  python point_labels.py alone
  python point_labels.py neighbours
  python point_labels.py line
"""
import json
import sys
import time

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F

from lift_splat import DATA, count
from zorder import z_number

NAMES = ["road", "sidewalk", "plants", "building", "vehicle", "person", "other"]
TEST = ["043", "119", "158", "101", "023", "078", "064"]


def small(a, *widths):
    """A small network that is used for every point in the same way."""
    layers = []
    for b in widths:
        layers += [nn.Linear(a, b), nn.LayerNorm(b), nn.ReLU()]
        a = b
    return nn.Sequential(*layers)


class Alone(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(small(4, 64, 128, 128), nn.Linear(128, 7))

    def forward(self, x, _):
        return self.net(x)


class Group(nn.Module):
    """For every centre: take the neighbours, run the small network, keep the largest numbers."""

    def __init__(self, a, *widths):
        super().__init__()
        self.net = small(a + 3, *widths)

    def forward(self, place, f, centre, near):
        relative = (place[near] - place[centre][:, None]) / 2.          # where is the neighbour, seen from the centre?
        return self.net(torch.cat([relative, f[near]], 2)).max(1).values


class Neighbours(nn.Module):
    """Three sizes of groups, and then the way back to every point."""

    def __init__(self):
        super().__init__()
        self.first = small(4, 32)
        self.group = nn.ModuleList([Group(32, 64, 64), Group(64, 96, 128), Group(128, 192, 256)])
        self.back = nn.ModuleList([small(256 + 128, 128), small(128 + 64, 96), small(96 + 32, 96)])
        self.out = nn.Linear(96, 7)

    def forward(self, x, plan):
        place, f, kept = x[:, :3] * 10, self.first(x), []
        for g, (centre, near, _, _) in zip(self.group, plan):
            kept.append(f)
            f, place = g(place, f, centre, near), place[centre]
        for b, f0, (_, _, three, weight) in zip(self.back, kept[::-1], plan[::-1]):
            f = b(torch.cat([(f[three] * weight[..., None]).sum(1), f0], 1))      # the three nearest centres
        return self.out(f)


class Block(nn.Module):
    """Attention inside of every piece of the line."""

    def __init__(self, width, heads=4):
        super().__init__()
        self.where, self.n1, self.n2 = small(3, width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.join, self.heads = nn.Linear(width, 3 * width), nn.Linear(width, width), heads
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, f, place, order, back, size=1024):
        g, p = f[order].reshape(-1, size, f.shape[1]), place[order].reshape(-1, size, 3)
        g = g + self.where((p - p.mean(1, keepdim=True)) / 4.)
        q, k, v = self.qkv(self.n1(g)).reshape(len(g), size, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        g = g + self.join(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(g.shape))
        g = g + self.mlp(self.n2(g))
        return g.reshape(-1, f.shape[1])[back]


class Line(nn.Module):
    """Four blocks. Every block uses another line: the bits of x, y and z take turns in another order."""

    def __init__(self, width=96):
        super().__init__()
        self.first = small(4, 64, width)
        self.blocks = nn.ModuleList([Block(width) for _ in range(4)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 7))

    def forward(self, x, plan):
        place, f = x[:, :3] * 10, self.first(x)
        for b, (order, back) in zip(self.blocks, plan):
            f = b(f, place, order, back)
        return self.out(f)


def groups(place):
    """Which centres, which neighbours? The first points are already random, so they can be the centres."""
    plan, p = [], place
    for centres, k in ((2048, 24), (512, 24), (128, 24)):
        c = np.arange(centres)
        near = cKDTree(p).query(p[c], k)[1]
        far, three = cKDTree(p[c]).query(p, 3)
        w = 1 / (far + 1e-3)
        plan.append([torch.tensor(a) for a in (c, near, three, (w / w.sum(1, keepdims=True)).astype(np.float32))])
        p = p[c]
    return plan


def lines(place):
    plan = []
    for axes in ([0, 1, 2], [1, 0, 2], [2, 0, 1], [1, 2, 0]):
        order = np.argsort(z_number(place[:, axes], .2))
        back = np.empty(len(order), np.int64)
        back[order] = np.arange(len(order))
        plan.append((torch.tensor(order), torch.tensor(back)))
    return plan


def load(path, turn=None, n=16384, rng=np.random):
    d = np.load(path)
    pick = rng.permutation(len(d["kind"]))[:n]
    p = d["points"][pick].astype(np.float32) / 100
    if turn is not None:                                    # training: another direction, sometimes a mirror
        c, s = np.cos(turn), np.sin(turn)
        p[:, :2] = p[:, :2] @ np.array([[c, s], [-s, c]], np.float32) * ([1, 1] if rng.rand() < .5 else [-1, 1])
    x = np.concatenate([p / 10, d["light"][pick, None].astype(np.float32) / 128 - .5], 1).astype(np.float32)
    return x, d["kind"][pick].astype(np.int64)


NETS = dict(alone=(Alone, lambda p: None), neighbours=(Neighbours, groups), line=(Line, lines))


@torch.no_grad()
def test(net, plan, files):
    net.eval()
    table = np.zeros((7, 7), np.int64)
    for path in files:
        x, y = load(path, rng=np.random.RandomState(0))
        found = net(torch.tensor(x), plan(x[:, :3] * 10)).argmax(1).numpy()
        np.add.at(table, (y, found), 1)
    net.train()
    return table.trace() / table.sum(), np.diag(table) / (table.sum(0) + table.sum(1) - np.diag(table))


if __name__ == "__main__":
    name, steps = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    torch.manual_seed(0), np.random.seed(0)
    files = sorted((DATA / "points").glob("*.npz"))
    train, hidden = [f for f in files if f.name[:3] not in TEST], [f for f in files if f.name[:3] in TEST]
    make, plan = NETS[name]
    net = make()
    print(f"{name}: {count(net):,} learned numbers, {len(train)} moments for training, {len(hidden)} from other streets for the test", flush=True)
    weight = torch.tensor([.5, 1., .7, .7, .8, 3., 1.2])                 # rare things count more
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    way = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    start = time.time()
    for step in range(1, steps + 1):
        x, y = load(train[np.random.randint(len(train))], np.random.uniform(0, 2 * np.pi))
        loss = F.cross_entropy(net(torch.tensor(x), plan(x[:, :3] * 10)), torch.tensor(y), weight=weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step(), opt.zero_grad(), way.step()
        if step % 250 == 0 or step == steps:
            right, iou = test(net, plan, hidden[::3] if step < steps else hidden)
            print(f"step {step:5d} {time.time() - start:5.0f} s   right: {right:.1%}   mean IoU {iou.mean():.3f}", flush=True)
            torch.save(net.state_dict(), DATA / "out" / f"points_{name}.pt")
    print({n: round(float(v), 3) for n, v in zip(NAMES, iou)})
    json.dump(dict(right=right, iou=dict(zip(NAMES, iou.tolist())), mean=float(iou.mean())), open(DATA / "out" / f"points_{name}.json", "w"))
