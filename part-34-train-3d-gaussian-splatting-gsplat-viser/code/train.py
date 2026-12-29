"""train.py : turns photos, cameras and a few points into a scene of soft blobs. Runs on a normal processor.

What it needs:   numpy, torch, scipy, and data/out/NAME/start.npz (made by cameras.py)
                 compile fast_raster.cpp first (see small_raster.py), or everything is about 20 times slower
What to expect:  30 to 90 minutes. The picture gets sharper, the number of blobs grows, and at the end you see the
                 quality of photos that were never used for the training.

  python train.py office                   # 7,000 steps
  python train.py office 3000              # fewer steps
  python train.py office 7000 fixed        # without adding and removing blobs
  python train.py office 7000 cameras      # also move the cameras a little (for cameras of one_pass)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn.functional import avg_pool2d, conv2d

from small_raster import rasterization                  # runs on every processor
# from gsplat import rasterization                      # the fast one, for a CUDA graphics card
from small_raster import turn_matrices

if rasterization.__module__.startswith("gsplat"):
    torch.set_default_device("cuda")

DATA = Path(__file__).resolve().parents[1] / "data" / "out"
SPEED = dict(means=1.6e-4, quats=1e-3, scales=5e-3, opacities=5e-2, colors=1.4e-3)      # how fast every number learns
SAVE = {1, 100, 300, 1000, 2000, 3000, 5000}


def first_blobs(points, colours):
    """Every point becomes a small round blob. Its size is the distance to its three neighbours."""
    away = cKDTree(points).query(points, 4)[0][:, 1:]
    size = np.sqrt((away ** 2).mean(1)).clip(1e-7)
    n = len(points)
    return dict(means=torch.tensor(points).float(),
                quats=torch.tensor([1., 0, 0, 0]).repeat(n, 1),
                scales=torch.tensor(np.log(size)).float()[:, None].repeat(1, 3),        # stored as a logarithm
                opacities=torch.logit(torch.full((n,), .1)),                            # 10 percent
                colors=torch.tensor(colours).float())


def draw(blobs, view, K, width, height):
    """One picture of the scene. The stored numbers become sizes above 0 and opacities between 0 and 1."""
    picture, solid, notes = rasterization(
        blobs["means"], blobs["quats"], blobs["scales"].exp(), blobs["opacities"].sigmoid(),
        blobs["colors"].clamp(min=0), view[None], K[None], width, height)
    return picture[0], notes


def window():
    x = torch.exp(-(torch.arange(11) - 5.) ** 2 / 4.5)
    return x / x.sum()


def similar(a, b):
    """SSIM: do small neighbourhoods look alike? 1 means the same."""
    def soft(x):
        n, w = x.shape[1], window()
        return conv2d(conv2d(x, w.view(1, 1, 1, 11).expand(n, 1, 1, 11), groups=n), w.view(1, 1, 11, 1).expand(n, 1, 11, 1), groups=n)
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    ma, mb, aa, bb, ab = soft(torch.cat([a, b, a * a, b * b, a * b], 1)).split(3, 1)
    return ((2 * ma * mb + 1e-4) * (2 * (ab - ma * mb) + 9e-4) / ((ma ** 2 + mb ** 2 + 1e-4) * (aa - ma ** 2 + bb - mb ** 2 + 9e-4))).mean()


def psnr(a, b):
    """Quality in decibels: more is better. 20 is blurry, 30 is good."""
    return float(-10 * torch.log10(((a.clamp(0, 1) - b) ** 2).mean()))


class Learner:
    """Adam, but for a list of blobs that can grow and shrink."""

    def __init__(self, blobs, size):
        self.blobs, self.size, self.steps = blobs, size, 0
        self.m = {k: torch.zeros_like(v) for k, v in blobs.items()}
        self.v = {k: torch.zeros_like(v) for k, v in blobs.items()}
        self.start_again()

    def start_again(self):
        self.blobs = {k: v.detach().requires_grad_() for k, v in self.blobs.items()}
        self.pull = torch.zeros(len(self.blobs["means"]))
        self.seen = torch.zeros(len(self.blobs["means"]))

    @torch.no_grad()
    def step(self, progress):
        self.steps += 1
        for name, x in self.blobs.items():
            g = x.grad
            self.m[name].lerp_(g, .1)
            self.v[name].mul_(.999).addcmul_(g, g, value=.001)
            speed = SPEED[name] * (self.size * .01 ** progress if name == "means" else 1)    # places slow down
            x -= speed * (self.m[name] / (1 - .9 ** self.steps)) / ((self.v[name] / (1 - .999 ** self.steps)).sqrt() + 1e-15)
            x.grad = None

    @torch.no_grad()
    def keep(self, good, new=None):
        """Removes blobs, and adds new ones."""
        for store in (self.blobs, self.m, self.v):
            for name in store:
                old = store[name].detach()[good]
                extra = [] if new is None else [new[name] if store is self.blobs else torch.zeros_like(new[name])]
                store[name] = torch.cat([old, *extra])
        self.start_again()

    @torch.no_grad()
    def densify(self, most, limit=.0002):
        """Where the training pulls hard, there are not enough blobs. Copy small ones, split large ones, remove empty ones."""
        blobs = self.blobs
        pull = self.pull / self.seen.clamp(min=1)
        hard = pull > limit
        room = most - len(pull)
        if hard.sum() > room:                                             # not more blobs than we allow
            hard = pull >= torch.topk(pull, room).values[-1] if room > 0 else torch.zeros_like(hard)
        size = blobs["scales"].exp().max(1).values
        copy, split = hard & (size <= .01 * self.size), hard & (size > .01 * self.size)
        new = [{k: v[copy].clone() for k, v in blobs.items()}]
        turn, sizes = turn_matrices(blobs["quats"][split]), blobs["scales"][split].exp()
        for _ in range(2):                                                # two smaller blobs, somewhere inside the large one
            half = {k: v[split].clone() for k, v in blobs.items()}
            half["means"] += torch.einsum("nij,nj->ni", turn, torch.randn_like(sizes) * sizes)
            half["scales"] = torch.log(sizes / 1.6)
            new.append(half)
        empty = (blobs["opacities"].sigmoid() < .005) | (size > .4 * self.size)
        self.keep(~(empty | split), {k: torch.cat([n[k] for n in new]) for k in blobs})
        return int(copy.sum()), int(split.sum()), int((empty & ~split).sum())

    @torch.no_grad()
    def opacity_reset(self):
        """All blobs become almost invisible. The ones that are needed come back, the others stay empty."""
        self.blobs["opacities"].clamp_(max=float(torch.logit(torch.tensor(.01))))
        self.m["opacities"].zero_()
        self.v["opacities"].zero_()


def small_moves(moves, views):
    """Six numbers per camera: a small turn and a small step."""
    w, step = moves[..., :3], moves[..., 3:]
    O = torch.zeros_like(w[..., 0])
    turn = torch.stack([O, -w[..., 2], w[..., 1], w[..., 2], O, -w[..., 0], -w[..., 1], w[..., 0], O], -1).view(*w.shape[:-1], 3, 3)
    turn = torch.linalg.matrix_exp(turn)
    top = torch.cat([turn @ views[..., :3, :3], turn @ views[..., :3, 3:] + step[..., None]], -1)
    return torch.cat([top, views[..., 3:, :]], -2)


if __name__ == "__main__":
    name = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 7000
    option = sys.argv[3] if len(sys.argv) > 3 else ""
    out = DATA / name / ("blobs" + option)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)

    z = np.load(DATA / name / "start.npz")
    photos, views, K = z["photos"], torch.tensor(z["views"]).float(), torch.tensor(z["K"]).float()
    count, height, width = photos.shape[:3]
    places = -(views[:, :3, :3].transpose(1, 2) @ views[:, :3, 3:])[..., 0]
    size = float((places - places.mean(0)).norm(dim=1).max()) * 1.1
    hidden = list(range(4, count, 8))                                     # every 8th photo stays hidden
    learn = [i for i in range(count) if i not in hidden]
    photo = lambda i: torch.tensor(photos[i]).float() / 255

    learner = Learner(first_blobs(z["points"], z["colours"] / 255), size)
    moves = torch.zeros(count, 6, requires_grad=True)
    mover = torch.optim.Adam([moves], 3e-4)
    most = 300_000
    print("%d photos to learn from, %d hidden, %d first blobs" % (len(learn), len(hidden), len(z["points"])), flush=True)

    def quality(which):
        with torch.no_grad():
            return np.mean([psnr(draw(learner.blobs, views[i], K, width, height)[0], photo(i)) for i in which])

    start, order, history = time.time(), [], []
    for step in range(1, steps + 1):
        if not order:
            order = list(np.random.permutation(learn))
        i = order.pop()
        view = small_moves(moves[i], views[i]) if option == "cameras" else views[i]
        shrink = 2 if step <= steps * .15 else 1                          # begin with small pictures
        w, h, lens, truth = width // shrink, height // shrink, K.clone(), photo(i)
        if shrink == 2:
            lens[:2] /= 2
            truth = avg_pool2d(truth.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)[:h, :w]

        picture, notes = draw(learner.blobs, view, lens, w, h)            # 1. render
        loss = .8 * (picture - truth).abs().mean() + .2 * (1 - similar(picture, truth))     # 2. compare
        notes["means2d"].retain_grad()
        loss.backward()                                                   # 3. backpropagate
        with torch.no_grad():
            seen = notes["gaussian_ids"]
            learner.pull[seen] += notes["means2d"].grad.norm(dim=1) * w / 2
            learner.seen[seen] += 1
        learner.step(step / steps)
        if option == "cameras":
            mover.step()
            mover.zero_grad()

        if option != "fixed":                                             # 4. densify
            if step % 100 == 0 and steps * .03 < step < steps * .6:
                copied, split, removed = learner.densify(most)
                if step % 500 == 0:
                    print("   copied %d, split %d, removed %d" % (copied, split, removed), flush=True)
            if step in (round(steps * .2), round(steps * .4)):
                learner.opacity_reset()

        if step % 250 == 0 or step == 1:
            history.append((step, time.time() - start, float(quality(hidden[::3])), len(learner.blobs["means"])))
            print("step %5d   %5.0f s   hidden photos: PSNR %.2f   %6d blobs" % tuple(history[-1]), flush=True)
        if step in SAVE or step == steps:
            np.savez(out / f"{step:05d}.npz", **{k: v.detach().cpu().numpy().astype(np.float32) for k, v in learner.blobs.items()})
    if option == "cameras":                                               # the hidden photos: move their cameras, not the blobs
        still = {k: v.detach() for k, v in learner.blobs.items()}
        for i in hidden:
            move = torch.zeros(6, requires_grad=True)
            tune = torch.optim.Adam([move], 1e-3)
            for _ in range(60):
                loss = (draw(still, small_moves(move, views[i]), K, width, height)[0] - photo(i)).abs().mean()
                tune.zero_grad()
                loss.backward()
                tune.step()
            moves.data[i] = move.detach()
        views = small_moves(moves.detach(), views)
    print("all hidden photos: PSNR %.2f" % quality(hidden))
    (out / "history.json").write_text(json.dumps(history))
    np.savez(out / "cameras.npz", views=views.cpu().numpy(), K=K.cpu().numpy(), width=width, height=height, hidden=hidden)
