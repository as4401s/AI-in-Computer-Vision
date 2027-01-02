"""splats.py : layer 2, the exact part. The points of the one pass become soft blobs, and training makes them sharp.
The cameras move a little, too, until every photo fits. The long explanation is in part 34 of the course.

What it needs:   numpy, scipy, torch, opencv-python, and FOLDER/pass.npz (made by map3d.py) and FOLDER/cameras.npz (made by adjust.py). Compile fast_raster.cpp first:
                 g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o fast_raster.so fast_raster.cpp
What to expect:  about 30 minutes for 48 photos on a small computer, and a file blobs.npz

  python splats.py ../data/table1 3000
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn.functional import conv2d

from small_raster import rasterization, turn_matrices      # with a CUDA graphics card: from gsplat import rasterization

SPEED = dict(means=1.6e-4, quats=1e-3, scales=5e-3, opacities=5e-2, colors=2.5e-3)      # how fast every number learns
WIDE, MOST = 640, 140_000                                                               # the size of the pictures, and not more blobs than that


def first_blobs(points, colours):
    """Every point becomes a small round blob. Its size is the distance to its three neighbours."""
    away = cKDTree(points).query(points, 4)[0][:, 1:]
    size = np.sqrt((away ** 2).mean(1)).clip(1e-6)
    n = len(points)
    return dict(means=torch.tensor(points).float(), quats=torch.tensor([1., 0, 0, 0]).repeat(n, 1),
                scales=torch.tensor(np.log(size)).float()[:, None].repeat(1, 3), opacities=torch.logit(torch.full((n,), .3)),
                colors=torch.tensor(colours).float())


def draw(blobs, view, K, width, height, paint=None):
    """One picture of the scene. paint: other numbers for every blob instead of its colour, for example its name or its depth."""
    picture, solid, notes = rasterization(blobs["means"], blobs["quats"], blobs["scales"].exp(), blobs["opacities"].sigmoid(),
                                          blobs["colors"].clamp(min=0) if paint is None else paint, view[None], K[None], width, height)
    return picture[0], solid[0, ..., 0], notes


WINDOW = torch.exp(-(torch.arange(11) - 5.) ** 2 / 4.5)
WINDOW = WINDOW / WINDOW.sum()


def similar(a, b):
    """SSIM: do small neighbourhoods look alike? 1 means the same."""
    def soft(x):
        n = x.shape[1]
        return conv2d(conv2d(x, WINDOW.view(1, 1, 1, 11).expand(n, 1, 1, 11), groups=n), WINDOW.view(1, 1, 11, 1).expand(n, 1, 11, 1), groups=n)
    a, b = a.permute(2, 0, 1)[None], b.permute(2, 0, 1)[None]
    ma, mb, aa, bb, ab = soft(torch.cat([a, b, a * a, b * b, a * b], 1)).split(3, 1)
    return ((2 * ma * mb + 1e-4) * (2 * (ab - ma * mb) + 9e-4) / ((ma ** 2 + mb ** 2 + 1e-4) * (aa - ma ** 2 + bb - mb ** 2 + 9e-4))).mean()


def psnr(a, b):
    """Quality in decibels: more is better. 20 is blurry, 30 is good."""
    return float(-10 * torch.log10(((a.clamp(0, 1) - b) ** 2).mean()))


def small_move(six, view):
    """Six numbers for a camera: a small turn and a small step."""
    w, O = six[:3], torch.zeros(())
    turn = torch.linalg.matrix_exp(torch.stack([O, -w[2], w[1], w[2], O, -w[0], -w[1], w[0], O]).view(3, 3))
    return torch.cat([torch.cat([turn @ view[:3, :3], turn @ view[:3, 3:] + six[3:, None]], 1), view[3:]], 0)


class Learner:
    """Adam, but for a list of blobs that can grow and shrink."""

    def __init__(self, blobs, size):
        self.blobs, self.size, self.steps = blobs, size, 0
        self.m = {k: torch.zeros_like(v) for k, v in blobs.items()}
        self.v = {k: torch.zeros_like(v) for k, v in blobs.items()}
        self.start_again()

    def start_again(self):
        self.blobs = {k: v.detach().requires_grad_() for k, v in self.blobs.items()}
        self.pull, self.seen = torch.zeros(len(self.blobs["means"])), torch.zeros(len(self.blobs["means"]))

    @torch.no_grad()
    def step(self, progress):
        self.steps += 1
        for name, x in self.blobs.items():
            self.m[name].lerp_(x.grad, .1)
            self.v[name].mul_(.999).addcmul_(x.grad, x.grad, value=.001)
            speed = SPEED[name] * (self.size * .01 ** progress if name == "means" else 1)
            x -= speed * (self.m[name] / (1 - .9 ** self.steps)) / ((self.v[name] / (1 - .999 ** self.steps)).sqrt() + 1e-15)
            x.grad = None
        self.blobs["colors"].clamp_(0, 1)
        self.blobs["scales"].clamp_(max=float(np.log(.25 * self.size)))

    def keep(self, good, new=()):
        for store in (self.blobs, self.m, self.v):
            for name in store:
                store[name] = torch.cat([store[name].detach()[good], *[n[name] if store is self.blobs else torch.zeros_like(n[name]) for n in new]])
        self.start_again()

    @torch.no_grad()
    def clean(self, places):
        """Removes empty blobs, and fog that hangs right in front of a camera."""
        fog = torch.cdist(self.blobs["means"], places).min(1).values < .3 * self.size
        self.keep(~(fog | (self.blobs["opacities"].sigmoid() < .01)))

    @torch.no_grad()
    def densify(self, limit=.0002):
        """Where the training pulls hard, there are not enough blobs. Copy small ones, split large ones, remove empty ones."""
        blobs, pull = self.blobs, self.pull / self.seen.clamp(min=1)
        hard, room = pull > limit, MOST - len(pull)
        if hard.sum() > room:
            hard = pull >= torch.topk(pull, room).values[-1] if room > 0 else torch.zeros_like(hard)
        size = blobs["scales"].exp().max(1).values
        copy, split = hard & (size <= .01 * self.size), hard & (size > .01 * self.size)
        new = [{k: v[copy].clone() for k, v in blobs.items()}]
        turn, sizes = turn_matrices(blobs["quats"][split]), blobs["scales"][split].exp()
        for _ in range(2):
            half = {k: v[split].clone() for k, v in blobs.items()}
            half["means"] += torch.einsum("nij,nj->ni", turn, torch.randn_like(sizes) * sizes)
            half["scales"] = torch.log(sizes / 1.6)
            new.append(half)
        self.keep(~split, new)


@torch.no_grad()
def exact_depth(z):
    """After the training, the blobs know the depth of every pixel much better than the one pass."""
    blobs = {k: torch.tensor(z[k]).float() for k in ("means", "quats", "scales", "opacities", "colors")}
    K, width, height, out, sure = torch.tensor(z["K"]), int(z["width"]), int(z["height"]), [], []
    for view in torch.tensor(z["views"]):
        far = (blobs["means"] @ view[2, :3] + view[2, 3])
        picture, solid, _ = draw(blobs, view, K, width, height, paint=torch.stack([far, far ** 2, far * 0], 1))
        mean = picture[..., 0] / solid.clamp(min=1e-3)
        spread = (picture[..., 1] / solid.clamp(min=1e-3) - mean ** 2).clamp(min=0).sqrt()
        out.append(mean.numpy())
        sure.append(((solid > .9) & (spread < .02 * mean)).numpy())              # an edge has two depths: leave it out
    return np.array(out), np.array(sure)


if __name__ == "__main__":
    from map3d import adjusted, pointmap
    folder, steps = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    torch.manual_seed(0)
    np.random.seed(0)
    first = adjusted(dict(np.load(folder / "pass.npz")), folder)              # the cameras of adjust.py
    files = sorted(folder.glob("*.jpg"))
    big = [cv2.imread(str(f))[..., ::-1] for f in files]
    high = round(WIDE * big[0].shape[0] / big[0].shape[1])
    photos = [torch.tensor(cv2.resize(p, (WIDE, high), interpolation=cv2.INTER_AREA).copy()).float() / 255 for p in big]
    half = [torch.tensor(cv2.resize(p, (WIDE // 2, high // 2), interpolation=cv2.INTER_AREA).copy()).float() / 255 for p in big]
    h, w = first["depth"].shape[1:]
    K = torch.tensor(first["intrinsics"].mean(0) * [[WIDE / w], [high / h], [1]]).float()
    views = torch.eye(4).repeat(len(files), 1, 1)
    views[:, :3] = torch.tensor(first["extrinsics"][:, :3])
    points, colours, every, limit = [], [], 7, np.percentile(first["depth_conf"], 20)
    for p, d, c, e, k in zip(big, first["depth"], first["depth_conf"], first["extrinsics"], first["intrinsics"]):
        good = np.zeros(d.shape, bool)
        good[np.random.randint(every)::every, np.random.randint(every)::every] = True
        good &= c > limit
        points.append(pointmap(d, e, k)[good])
        colours.append(cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA)[good] / 255)
    points, colours = np.concatenate(points), np.concatenate(colours)
    places = -(views[:, :3, :3].transpose(1, 2) @ views[:, :3, 3:])[..., 0]
    size = float((places - places.mean(0)).norm(dim=1).max()) * 1.1
    hidden = list(range(5, len(files), 8))                                   # these photos are never used for the blobs
    learn = [i for i in range(len(files)) if i not in hidden]
    learner = Learner(first_blobs(points, colours), size)
    moves = torch.zeros(len(files), 6, requires_grad=True)
    lens = torch.zeros(1, requires_grad=True)                                # the lens may change a little, too
    m1, m2, looks = torch.zeros(len(files), 6), torch.zeros(len(files), 6), torch.zeros(len(files))     # Adam, but every camera has its own memory
    mover = torch.optim.Adam([lens], 1e-5)
    print(f"{len(learn)} photos to learn from, {len(hidden)} hidden, {len(points)} first blobs", flush=True)

    def zoom(small=1):
        k = K / small
        return torch.stack([torch.stack([k[0, 0] * lens.exp()[0], k[0, 1], k[0, 2]]), torch.stack([k[1, 0], k[1, 1] * lens.exp()[0], k[1, 2]]), torch.tensor([0, 0, 1.])])

    start, order, cleaned = time.time(), [], 0
    for step in range(1, steps + 1):
        order = order or list(np.random.permutation(len(files)))
        i, small = order.pop(), 2 if step <= steps * .3 else 1
        truth = half[i] if small == 2 else photos[i]
        picture, _, notes = draw(learner.blobs if i in learn else {k: v.detach() for k, v in learner.blobs.items()}, small_move(moves[i], views[i]), zoom(small), truth.shape[1], truth.shape[0])
        loss = .8 * (picture - truth).abs().mean() + .2 * (1 - similar(picture, truth))
        if i in learn:
            notes["means2d"].retain_grad()
        loss.backward()
        with torch.no_grad():                                                # the cameras: also the ones of the hidden photos
            g, looks[i] = moves.grad[i], looks[i] + 1
            m1[i], m2[i] = .8 * m1[i] + .2 * g, .95 * m2[i] + .05 * g ** 2
            moves[i] -= 1e-4 * .05 ** (step / steps) * (m1[i] / (1 - .8 ** looks[i])) / ((m2[i] / (1 - .95 ** looks[i])).sqrt() + 1e-12)
            moves.grad = None
        mover.param_groups[0]["lr"] = 1e-5 * .05 ** (step / steps)
        mover.step()
        mover.zero_grad()
        if i in learn:
            with torch.no_grad():
                seen = notes["gaussian_ids"]
                learner.pull[seen] += notes["means2d"].grad.norm(dim=1) * truth.shape[1] / 2
                learner.seen[seen] += 1
            learner.step(step / steps)
            if step % 100 < 1 + len(hidden) and step - cleaned > 50:
                cleaned = step
                if steps * .05 < step < steps * .6:
                    learner.densify()
                learner.clean(places)
        if step % 250 == 0 or step == 1:
            with torch.no_grad():
                good = np.mean([psnr(draw(learner.blobs, small_move(moves[i], views[i]), zoom(), WIDE, high)[0], photos[i]) for i in hidden])
            print(f"step {step:5d}  {time.time() - start:5.0f} s   hidden photos: PSNR {good:.2f}   {len(learner.blobs['means'])} blobs", flush=True)
            np.savez(folder / f"blobs.npz", views=torch.stack([small_move(m, v) for m, v in zip(moves, views)]).detach().numpy(), K=zoom().detach().numpy(),
                     width=WIDE, height=high, hidden=hidden, size=size, **{k: v.detach().numpy().astype(np.float32) for k, v in learner.blobs.items()})
