"""find_pose.py : where is the mug, and how is it turned? The networks have never seen this mug in the training.

  1. guess     504 rotations around the mug, all at the place that the depth camera sees in the box
  2. refine    draw every guess, compare it with the photo, correct it, and again: five times
  3. judge     give every corrected guess a score, and keep the best one

What it needs:   torch, numpy, pillow, data/mug (some moments of a real video) and data/out/refiner.pt, judge.pt
What to expect:  the best pose, and how far it is from the truth. About one minute per photo without a graphics card
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pose import angle_between, axis_angle, guesses
from pose_net import Judge, Refiner
from render import SIZE, Thing, draw, measured_from

DATA = Path(__file__).resolve().parents[1] / "data"


def load(net, name):
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(DATA / "out" / name, weights_only=True).items()})
    return net.eval()


class Moment:
    """One picture of the camera: colours, distances in millimetres, and the box that a detector gives us."""

    def __init__(self, colour, depth, K, box):
        self.colour = torch.tensor(np.asarray(colour) / 255, dtype=torch.float32)
        self.depth = torch.tensor(np.asarray(depth), dtype=torch.float32)
        self.K, self.box = K, box

    def place(self):
        """The first guess for the place: the middle of the box, at the middle distance inside of the box."""
        x, y, w, h = [int(v) for v in self.box]
        z = self.depth[y:y + h, x:x + w]
        z = float(z[z > 0].median())
        return torch.tensor([(x + w / 2 - self.K[0, 2]) / self.K[0, 0] * z, (y + h / 2 - self.K[1, 2]) / self.K[1, 1] * z, z], dtype=torch.float32)

    def crop(self, t, diameter):
        """Cut out the photo around every guess: B x 6 x SIZE x SIZE, the same crop as the drawing."""
        f = self.K[0, 0]
        side = 1.2 * diameter * f / t[:, 2]
        grid = (torch.arange(SIZE) + .5) / SIZE - .5
        u = (f * t[:, 0] / t[:, 2] + self.K[0, 2])[:, None] + side[:, None] * grid
        v = (f * t[:, 1] / t[:, 2] + self.K[1, 2])[:, None] + side[:, None] * grid
        H, W = self.depth.shape
        i, j = v.floor().long()[:, :, None].expand(-1, -1, SIZE), u.floor().long()[:, None, :].expand(-1, SIZE, -1)
        ok = (i >= 0) & (i < H) & (j >= 0) & (j < W)
        i, j = i.clamp(0, H - 1), j.clamp(0, W - 1)
        z = self.depth[i, j] * ok
        x = (u[:, None, :] - self.K[0, 2]) / f * z
        y = (v[:, :, None] - self.K[1, 2]) / f * z
        return torch.cat([(self.colour[i, j] * ok[..., None]).permute(0, 3, 1, 2), torch.stack([x, y, z], 1)], 1)


@torch.no_grad()
def compare(thing, moment, R, t, f):
    """The two pictures that the networks see."""
    drawing = measured_from(draw(thing, R, t, t, f, n=16000), t, thing.diameter)
    return drawing, measured_from(moment.crop(t, thing.diameter), t, thing.diameter)


@torch.no_grad()
def refine(net, thing, moment, R, t, rounds=5, keep=None):
    """Draw, compare, correct. And again."""
    f = float(moment.K[0, 0])
    for _ in range(rounds):
        new = [], []
        for a in range(0, len(R), 64):
            r, p = R[a:a + 64], t[a:a + 64]
            dt, dr = net(*compare(thing, moment, r, p, f))
            new[0].append(axis_angle(dr) @ r)                      # turn it a little
            new[1].append(p + dt * thing.diameter / 2)             # and move it a little
        R, t = torch.cat(new[0]), torch.cat(new[1])
        if keep is not None:
            keep.append((R, t))
    return R, t


@torch.no_grad()
def judge(net, thing, moment, R, t):
    """One score for every guess. All guesses are compared with each other, too."""
    f = float(moment.K[0, 0])
    features = [net.features(*compare(thing, moment, R[a:a + 64], t[a:a + 64], f)) for a in range(0, len(R), 64)]
    return net(torch.cat(features)[None])[0]


def add(points, R, t, R0, t0):
    """ADD: how far is every point from its true place? The mean, in millimetres."""
    return float(((points @ R.T + t) - (points @ R0.T + t0)).norm(dim=1).mean())


def add_s(points, R, t, R0, t0):
    """ADD-S: how far is every point from the nearest point of the true thing?"""
    return float(torch.cdist(points @ R.T + t, points @ R0.T + t0).min(1).values.mean())


def moment(k):
    d = json.load(open(DATA / "mug" / f"{k:04d}.json"))
    m = Moment(Image.open(DATA / "mug" / f"{k:04d}.jpg"), np.array(Image.open(DATA / "mug" / f"{k:04d}.png")) * .1, np.array(d["K"]).reshape(3, 3), d["box"])
    return m, torch.tensor(d["R"], dtype=torch.float32).reshape(3, 3), torch.tensor(d["t"], dtype=torch.float32)


if __name__ == "__main__":
    thing = Thing(DATA / "objects" / "14.npz")
    refiner, judge_net = load(Refiner(), "refiner.pt"), load(Judge(), "judge.pt")
    points = thing.points[:2000]
    for k in map(int, sys.argv[1:] or [1]):
        torch.manual_seed(0)                                        # the drawings use random points: like this, everybody gets the same result
        m, R0, t0 = moment(k)
        t0 = t0 + R0 @ thing.middle                                 # we count from the middle of the thing
        start = time.time()
        R = guesses()
        t = m.place()[None].repeat(len(R), 1)
        print(f"moment {k}: {len(R)} guesses, the nearest one is wrong by {angle_between(R, R0).min():.0f} degrees and {float((t[0] - t0).norm()):.0f} mm")
        rounds = [(R, t)]
        R, t = refine(refiner, thing, m, R, t, keep=rounds)
        good = (angle_between(R, R0) < 10).sum()
        s = judge(judge_net, thing, m, R, t)
        b = s.argmax()
        print(f"  after five rounds, {good} guesses are right within 10 degrees")
        print("  the best score, after every round:", ", ".join(f"{angle_between(r[b], R0):.0f}" for r, _ in rounds), "degrees")
        print(f"  the best score: wrong by {angle_between(R[b], R0):.1f} degrees and {float((t[b] - t0).norm()):.1f} mm,"
              f" ADD {add(points, R[b], t[b], R0, t0):.1f} mm, ADD-S {add_s(points, R[b], t[b], R0, t0):.1f} mm   ({time.time() - start:.0f} s)")
