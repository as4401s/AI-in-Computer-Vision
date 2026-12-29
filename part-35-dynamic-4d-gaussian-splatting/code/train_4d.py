"""train_4d.py : a small world that moves, made of blobs. Three ways: blobs that can not move, a deformation field
(4DGS), and a few shared motions (Shape of Motion).

What it needs:   numpy, opencv-python, torch, scipy, the films in data/robot_world, and the code of part 34
                 (compile fast_raster.cpp there first, see small_raster.py)
What to expect:  10 to 30 minutes for each way, and the quality for two cameras that were never used

  python train_4d.py still
  python train_4d.py planes          # starts from the result of "still", like the paper
  python train_4d.py motions
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from torch.nn.functional import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part-34-train-3d-gaussian-splatting-gsplat-viser" / "code"))
from small_raster import rasterization
from train import Learner, first_blobs, psnr, similar

from motion import DeformationField, SharedMotions, chain, quaternion

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "out"
HIDDEN = [5, 12]                                                        # these two cameras stay secret
MOTIONS = 16


def load():
    """Films [camera, moment, height, width, 3], the camera tables, and the lens."""
    films = []
    for path in sorted((DATA / "robot_world").glob("cam*.mp4")):
        film, pictures = cv2.VideoCapture(str(path)), []
        while (answer := film.read())[0]:
            pictures.append(answer[1][..., ::-1])
        films.append(pictures)
    info = json.loads((DATA / "robot_world" / "cameras.json").read_text())
    return np.array(films), torch.tensor(info["views"]).float(), torch.tensor(info["K"]).float()


def render(blobs, view, K, size, moved=None):
    """Draws the blobs. moved = the places, turns and sizes at this moment."""
    places, turns, sizes = moved or (blobs["means"], blobs["quats"], blobs["scales"])
    picture, _, notes = rasterization(places, turns, sizes.exp(), blobs["opacities"].sigmoid(), blobs["colors"].clamp(min=0),
                                      view[None], K[None], *size)
    return picture[0], notes


def move(blobs, way, net, m, moments):
    """Where are the blobs at moment m?"""
    if way == "still" or net is None:
        return None
    if way == "planes":
        shift, turn, size = net(blobs["means"].detach() / 4, torch.tensor([2 * m / (moments - 1) - 1]))
        return blobs["means"] + shift, blobs["quats"] + turn, blobs["scales"] + size
    places, R = net(blobs["means"], m)
    return places, chain(quaternion(R), normalize(blobs["quats"], dim=1)), blobs["scales"]


if __name__ == "__main__":
    way = sys.argv[1]
    torch.manual_seed(0)
    np.random.seed(0)
    OUT.mkdir(exist_ok=True)
    films, views, K = load()
    cameras, moments, h, w = films.shape[:4]
    learn = [c for c in range(cameras) if c not in HIDDEN]
    truth = lambda c, m: torch.tensor(films[c, m]).float() / 255
    loss_of = lambda a, b: .8 * (a - b).abs().mean() + .2 * (1 - similar(a, b))
    start = time.time()

    def quality(blobs, net):
        with torch.no_grad():
            return np.mean([psnr(render(blobs, views[c], K, (w, h), move(blobs, way, net, m, moments))[0], truth(c, m))
                            for c in HIDDEN for m in range(0, moments, 6)])

    # 1. the basic pose. "motions" looks only at moment 0, the others look at all moments
    if way == "planes" and (OUT / "still.npz").exists():
        blobs = {k: torch.tensor(v) for k, v in np.load(OUT / "still.npz").items()}
    else:
        points = np.random.uniform([-3.4, 0, -3.4], [3.4, 2.1, 3.4], (30000, 3))
        points[:10000, 1] *= .02                                         # many of them close to the floor
        learner = Learner(first_blobs(points, np.full((30000, 3), .4)), 5.)
        steps = 2500 if way == "motions" else 4000
        for step in range(1, steps + 1):
            c, m = np.random.choice(learn), 0 if way == "motions" else np.random.randint(moments)
            picture, notes = render(learner.blobs, views[c], K, (w, h))
            loss = loss_of(picture, truth(c, m))
            notes["means2d"].retain_grad()
            loss.backward()
            with torch.no_grad():
                seen = notes["gaussian_ids"]
                learner.pull[seen] += notes["means2d"].grad.norm(dim=1) * w / 2
                learner.seen[seen] += 1
            learner.step(step / steps)
            if step % 100 == 0 and 200 < step < steps * .6:
                learner.densify(45000)
            if step == steps // 4:
                learner.opacity_reset()
            if step in (250, 1000, steps):                               # a picture of a secret camera, for the film
                with torch.no_grad():
                    picture = render(learner.blobs, views[HIDDEN[0]], K, (w, h))[0]
                cv2.imwrite(str(OUT / f"{way}_basic_{step:05d}.jpg"), (picture.clamp(0, 1).numpy()[..., ::-1] * 255).astype(np.uint8), [1, 95])
            if step % 500 == 0:
                print("basic pose  step %5d  %4.0f s  %6d blobs  loss %.3f" % (step, time.time() - start, len(learner.blobs["means"]), loss.item()), flush=True)
        blobs = {k: v.detach() for k, v in learner.blobs.items()}

    # 2. learn to move
    net = None
    if way != "still":
        blobs = {k: v.requires_grad_() for k, v in blobs.items()}
        speed = dict(means=2e-4, quats=5e-4, scales=2e-3, opacities=1e-2, colors=1e-3)
        groups = [dict(params=[blobs[k]], lr=v) for k, v in speed.items()]
        if way == "planes":
            net, steps = DeformationField(), 8000
            groups += [dict(params=net.sheets.parameters(), lr=1.6e-3 * 4), dict(params=[p for n, p in net.named_parameters() if "sheets" not in n], lr=8e-4)]
        else:
            net, steps = SharedMotions(len(blobs["means"]), MOTIONS, moments), 6000
            places = blobs["means"].detach().numpy()
            high = places[(places[:, 1] > .06) & (blobs["opacities"].detach().numpy() > -1)]
            centres = kmeans2(high, MOTIONS - 1, seed=1, minit="++")[0]  # blobs that are close together start with the same motion
            with torch.no_grad():
                far = torch.cdist(blobs["means"], torch.tensor(centres).float())
                net.weights[:, 1:] = -(far / .12) ** 2 / 2
                net.weights[:, 0] = torch.where(blobs["means"][:, 1] < .06, 0., -30.)            # the floor: motion 0
                net.weights -= net.weights.max(1, keepdim=True).values
                net.weights.clamp_(min=-8)
            groups += [dict(params=[net.weights], lr=2e-2), dict(params=[net.turns, net.steps], lr=3e-3)]
        tune = torch.optim.Adam(groups, eps=1e-15)
        plan = torch.optim.lr_scheduler.LambdaLR(tune, lambda s: .1 ** max(0, s / steps * 1.5 - .5))
        for step in range(steps + 1):
            last = moments - 1
            if way == "motions" and step < 80 * (moments - 1):           # one new moment after 80 steps, it starts where the last one ended
                last = step // 80 + 1
                if step % 80 == 0:
                    with torch.no_grad():
                        before = max(0, last - 2)
                        for p in (net.turns, net.steps):
                            p[:, last:] = (2 * p[:, last - 1] - p[:, before])[:, None]
                            for key in ("exp_avg", "exp_avg_sq"):
                                if p in tune.state:
                                    tune.state[p][key][:, last:] = 0
            m = last if way == "motions" and np.random.rand() < .4 else np.random.randint(last + 1)
            c = np.random.choice(learn)
            loss = loss_of(render(blobs, views[c], K, (w, h), move(blobs, way, net, m, moments))[0], truth(c, m))
            if way == "motions":                                         # motions are smooth
                p = torch.cat([net.turns, net.steps], 2)[:, :last + 1]
                if last > 1:
                    loss = loss + .05 * (p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2]).abs().mean()
            else:                                                        # neighbours in a sheet are similar
                loss = loss + 1e-3 * sum((s[..., 1:, :] - s[..., :-1, :]).pow(2).mean() + (s[..., 1:] - s[..., :-1]).pow(2).mean() for s in net.sheets)
            tune.zero_grad()
            loss.backward()
            tune.step()
            plan.step()
            if step in (0, 250, 500, 1000, 2000, 4000, steps):           # a picture of a secret camera, for the film
                with torch.no_grad():
                    picture = render(blobs, views[HIDDEN[0]], K, (w, h), move(blobs, way, net, 24, moments))[0]
                cv2.imwrite(str(OUT / f"{way}_{step:05d}.jpg"), (picture.clamp(0, 1).numpy()[..., ::-1] * 255).astype(np.uint8), [1, 95])
            if step % 500 == 0:
                print("motion      step %5d  %4.0f s  up to moment %2d  loss %.3f" % (step, time.time() - start, last, loss.item()), flush=True)
        torch.save(net.state_dict(), OUT / f"{way}.pt")

    print("%s: secret cameras, PSNR %.1f, %d blobs, %.0f minutes" % (way, quality(blobs, net), len(blobs["means"]), (time.time() - start) / 60))
    np.savez(OUT / f"{way}.npz", **{k: v.detach().numpy() for k, v in blobs.items()})
