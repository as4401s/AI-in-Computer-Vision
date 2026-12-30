"""invent.py : things that do not exist. Boxes, cups, tubes, cones, balls and handles, put together by chance.

Fourteen scanned things are not many. A network could learn them by heart, and then a new thing would be a problem.
So we invent hundreds of new ones, in all colours. (FoundationPose uses more than 40,000 things from a public collection.)

What it needs:   numpy, torch
What to expect:  data/out/invented.png with 32 examples
"""
import numpy as np
import torch

from pose import axis_angle


def part(rng, n):
    """Points and normals on one simple shape, about 1 large."""
    kind = rng.choice(["box", "cup", "tube", "ball", "cone", "handle"])
    a, s = rng.uniform(0, 2 * np.pi, n), rng.uniform(-1, 1, n)
    if kind == "box":
        size, axis = rng.uniform(.2, 1, 3), rng.integers(0, 3, n)
        p = rng.uniform(-1, 1, (n, 3))
        normal = np.zeros((n, 3))
        normal[np.arange(n), axis] = np.sign(s)
        p[np.arange(n), axis] = np.sign(s)
        return p * size, normal
    if kind == "ball":
        v = rng.normal(size=(n, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        size = rng.uniform(.4, 1, 3)
        w = v / size
        return v * size, w / np.linalg.norm(w, axis=1, keepdims=True)
    if kind == "handle":                                                   # a part of a ring
        r, thick = rng.uniform(.4, .8), rng.uniform(.06, .2)
        a = rng.uniform(0, rng.uniform(2.5, 6.3), n)
        b = rng.uniform(0, 2 * np.pi, n)
        out = np.stack([np.cos(a), np.sin(a), 0 * a], 1)
        normal = np.cos(b)[:, None] * out + np.sin(b)[:, None] * [0, 0, 1]
        return out * r + thick * normal, normal
    r, h, top = rng.uniform(.25, .8), rng.uniform(.3, 1), rng.uniform(.3, 1) if kind == "cone" else 1.
    k = r * (1 + (top - 1) * (s + 1) / 2)
    p = np.stack([k * np.cos(a), k * np.sin(a), h * s], 1)                 # the wall
    normal = np.stack([np.cos(a), np.sin(a), 0 * a + r * (1 - top) / (2 * h)], 1)
    q = np.sqrt(rng.uniform(0, 1, n))
    lid = rng.random(n) < .3                                               # top and bottom
    up = rng.random(n) < .5
    p[lid] = np.stack([q * k * np.cos(a), q * k * np.sin(a), np.where(up, h, -h)], 1)[lid]
    p[lid, :2] *= np.where(up, r * top, r)[lid, None] / k[lid, None]
    normal[lid] = np.stack([0 * a, 0 * a, np.where(up, 1., -1.)], 1)[lid]
    if kind == "cup":                                                      # no lid on top, but a wall that looks inside
        inside = (rng.random(n) < .4) & ~lid
        p[inside, :2] *= .94
        normal[inside] *= -1
        p[lid & up, 2] = -.9 * h
    return p, normal / np.linalg.norm(normal, axis=1, keepdims=True)


def paint(rng, p):
    """One colour, or stripes, or blocks of colours."""
    c = rng.uniform(0, 1, (4, 3)) * rng.uniform(.3, 1)
    kind = rng.integers(0, 4)
    if kind == 0:
        k = np.zeros(len(p), int)
    elif kind == 1:
        k = np.floor(p @ rng.normal(size=3) * rng.uniform(2, 10)).astype(int) % 2
    else:
        k = (np.floor(p * rng.uniform(1, 6)).astype(int) @ [1, 2, 3]) % 4
    return c[k]


class Invented:
    """The same names as a scanned thing, so the renderer does not see a difference."""

    def __init__(self, seed, n=20000):
        rng = np.random.default_rng(seed)
        P, N, C = [], [], []
        parts = rng.integers(2, 5)
        for i in range(parts):
            p, normal = part(rng, n // parts)
            R = axis_angle(torch.tensor(rng.normal(size=3) * (1.5 if rng.random() < .5 else 0), dtype=torch.float32)).numpy()
            size = 1. if i == 0 else rng.uniform(.25, .8)
            P.append(p * size @ R.T + (0 if i == 0 else rng.normal(size=3) * .6)), N.append(normal @ R.T), C.append(paint(rng, p))
        P, N, C = np.concatenate(P), np.concatenate(N), np.concatenate(C)
        P = P - (P.max(0) + P.min(0)) / 2
        some = P[rng.permutation(len(P))[:1500]]
        self.diameter = float(rng.uniform(80, 260))
        P = P / np.linalg.norm(some[:, None] - some[None], axis=2).max() * self.diameter
        order = rng.permutation(len(P))
        self.points, self.normal, self.colour = [torch.tensor(a[order], dtype=torch.float32) for a in (P, N, C)]
        self.middle, self.symmetric = torch.zeros(3), False


if __name__ == "__main__":
    from PIL import Image
    from render import draw, DATA_OUT
    from pose import guesses
    G = guesses()
    row = []
    for i in range(32):
        t = torch.tensor([[0., 0, 900]])
        row.append(draw(Invented(i), G[[i * 13]], t, t, 1000.)[0, :3].permute(1, 2, 0).numpy())
    Image.fromarray((np.concatenate([np.concatenate(row[k:k + 8], 1) for k in range(0, 32, 8)]) * 255).astype(np.uint8)).resize((2048, 1024), 0).save(DATA_OUT / "invented.png")
