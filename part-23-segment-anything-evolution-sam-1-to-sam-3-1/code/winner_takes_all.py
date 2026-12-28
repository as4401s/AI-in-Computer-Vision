"""One click, three possible answers: why a network needs three mouths, and why only the best one may learn.

What it needs:   torch, numpy
What to expect:  a tiny network learns twice for some minutes: with one answer, and with three answers
                 and the winner-takes-all loss; then the overlap with the truth on new pictures

The pictures: a label on a parcel, and the parcel in a row of parcels. The click always hits the label.
But what did the person mean: the label, the parcel, or the whole row? The truth is one of the three, by chance.
"""
import pathlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = pathlib.Path(__file__).resolve().parent.parent / "data/results"
SIZE = 32


def scene(rng):
    """One picture, the click, and the three masks that would all be right."""
    y, x = np.mgrid[:SIZE, :SIZE]
    h, w = rng.integers(9, 13), rng.integers(8, 11)                      # the size of a parcel
    top, left = rng.integers(3, SIZE - h - 2), rng.integers(1, SIZE - 3 * w)
    pick = rng.integers(3)                                               # which of the three parcels gets the click
    inside = lambda t, l, hh, ww: (y >= t) & (y < t + hh) & (x >= l) & (x < l + ww)
    row = inside(top, left, h, 3 * w)
    picture = .15 + .05 * rng.random((SIZE, SIZE))
    for i in range(3):
        picture[inside(top, left + i * w, h, w)] = rng.uniform(.4, .7)
        picture[inside(top, left + i * w, h, 1)] = .1                    # a dark line between two parcels
        if i == pick:
            t, l = top + rng.integers(2, h - 5), left + i * w + rng.integers(2, w - 4)
            label, parcel = inside(t, l, 4, 4), inside(top, left + i * w, h, w)
            picture[label] = .95
    click = np.exp(-((y - t - 1.5) ** 2 + (x - l - 1.5) ** 2) / 1.)
    return np.stack([picture, click]), np.stack([label, parcel, row])


def batch(rng, n):
    """A stack of pictures, and for every picture one of its three masks as the truth."""
    pictures, masks = zip(*[scene(rng) for _ in range(n)])
    truth = np.stack([m[rng.integers(3)] for m in masks])
    return torch.tensor(np.stack(pictures)).float(), torch.tensor(truth).float(), np.stack(masks)


def network(answers):
    """A few convolutions that look further and further; at the end one map for every answer."""
    layers, last = [], 2
    for rate in (1, 2, 4, 6, 4, 2, 1):
        layers += [nn.Conv2d(last, 24, 3, padding=rate, dilation=rate), nn.GroupNorm(4, 24), nn.ReLU()]
        last = 24
    return nn.Sequential(*layers, nn.Conv2d(24, answers, 1))


def losses(maps, truth):
    """One loss for every answer: how wrong is every pixel (cross-entropy), and how well do the shapes fit (Dice)?"""
    truth = truth[:, None].expand_as(maps)
    pixels = F.binary_cross_entropy_with_logits(maps, truth, reduction="none").mean((2, 3))
    sure = maps.sigmoid()
    dice = (2 * (sure * truth).sum((2, 3)) + 1) / (sure.sum((2, 3)) + truth.sum((2, 3)) + 1)
    return pixels + 1 - dice


def train(answers, steps=900):
    """Only the answer with the smallest loss learns. With one answer, this is the normal way.

    The first 100 steps are a common start for all answers. Without it, one answer wins every time,
    and the other two never learn anything (try it: change 100 to 0).
    """
    torch.manual_seed(0)
    rng, net = np.random.default_rng(0), network(answers)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for step in range(steps):
        picture, truth, _ = batch(rng, 32)
        loss = losses(net(picture), truth)                   # 32 pictures, and one loss for every answer
        best = loss.min(1).values                            # the winner takes it all
        if step < 100:
            best = loss.mean(1)                              # a common start: all answers learn
        opt.zero_grad()
        best.mean().backward()
        opt.step()
    return net.eval()


def overlap(a, b):
    """Intersection over union."""
    return (a & b).sum() / max(1, (a | b).sum())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    keep = {}
    for answers in (1, 3):
        net = train(answers)
        picture, truth, masks = batch(np.random.default_rng(1), 200)
        with torch.no_grad():
            sure = net(picture).sigmoid().numpy()
        found = np.array([[max(overlap(s > .5, m[k]) for s in p) for k in range(3)] for p, m in zip(sure, masks)])
        print(f"{answers} answer(s): overlap with the label {found[:, 0].mean():.2f}, "
              f"the parcel {found[:, 1].mean():.2f}, the row {found[:, 2].mean():.2f}, mean {found.mean():.2f}")
        keep[f"sure{answers}"] = sure[:8]
    np.savez_compressed(OUT / "winner.npz", picture=picture[:8].numpy(), masks=masks[:8], **keep)
