"""train_pose.py : the networks learn from drawings only. The mug is never shown.

Every step: take a thing (13 are scanned, 300 are invented), draw it in a random pose in front of a random background, cover a part of it, add noise.
This is "the photo". Then take a pose that is a little wrong. The refiner must say what is wrong.
The judge gets several wrong poses of the same photo, and must give the best score to the best one.

What it needs:   torch, numpy, data/objects (made by prepare_objects.py)
What to expect:  half an hour for each network on a laptop or desktop with Python

  python train_pose.py refiner 12000
  python train_pose.py judge 6000

And without the invented things, to see why we need them (it saves refiner_scanned.pt):

  python train_pose.py refiner 12000 scanned
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from invent import Invented
from pose import axis_angle, to_axis_angle
from pose_net import Judge, Refiner, count
from render import SIZE, Thing, crop_place, draw, measured_from

DATA = Path(__file__).resolve().parents[1] / "data"
MUG = 14                                                                  # we test with the mug, so it is not in the training


def background(B, t, diameter):
    """Something behind and around the thing: a table that is tilted, and soft coloured spots."""
    spots = F.interpolate(torch.rand(B, 3, *np.random.choice([2, 4, 9, 20], 2)), (SIZE, SIZE), mode="bilinear")
    fine = F.interpolate(torch.rand(B, 3, 32, 32), (SIZE, SIZE), mode="bilinear")
    colour = (spots * .8 + fine * .2) * torch.rand(B, 1, 1, 1)
    u = torch.linspace(-.6, .6, SIZE)
    x, y = u[None, None, :].expand(B, SIZE, SIZE) * diameter, u[None, :, None].expand(B, SIZE, SIZE) * diameter
    slope = torch.randn(B, 2, 1, 1) * .7
    behind = diameter * (torch.rand(B, 1, 1) * 1.6 - .1)
    z = t[:, 2, None, None] + behind + slope[:, 0] * x + slope[:, 1] * y
    return torch.cat([colour, torch.stack([t[:, 0, None, None] + x, t[:, 1, None, None] + y, z], 1)], 1)


def cover(picture, t, diameter):
    """Sometimes a box stands in front of the thing."""
    B = len(picture)
    for i in range(B):
        if np.random.rand() < .45:
            h, w = np.random.randint(8, 40, 2)
            a, b = np.random.randint(-6, SIZE - 6, 2)
            box = picture[i, :, max(a, 0):a + h, max(b, 0):b + w]
            z = float(t[i, 2]) - diameter * np.random.uniform(.3, 1.2)
            box[3:5] *= z / box[5:6].clamp(min=1)
            box[5] = z
            box[:3] = torch.rand(3, 1, 1)
    return picture


def camera_noise(x, valid=True):
    """Colours change with the light; the distances are a little wrong, and some are missing."""
    B = len(x)
    c = x[:, :3] * (torch.rand(B, 1, 1, 1) * .9 + .4) * (torch.rand(B, 3, 1, 1) * .4 + .8) + torch.randn(B, 3, SIZE, SIZE) * .06
    grey = c.mean(1, keepdim=True)
    c = (grey + (c - grey) * (torch.rand(B, 1, 1, 1) * .8 + .5)).clamp(0, 1)
    z = x[:, 5:6]
    error = 1 + (torch.randn_like(z) * 2. + F.interpolate(torch.randn(B, 1, 8, 8) * 3., (SIZE, SIZE), mode="bilinear")) / z.clamp(min=100)
    place = x[:, 3:] * error
    lost = (torch.rand(B, 1, SIZE, SIZE) < .03) | (F.interpolate(torch.rand(B, 1, 9, 9), (SIZE, SIZE), mode="bilinear") > .93)
    return torch.cat([c, place * ~lost], 1)


def photo(thing, R, t, crop_t, f):
    """A drawing that shall look like a photo."""
    x = draw(thing, R, t, crop_t, f, n=16000)
    full = x[:, 5:6] > 0
    x = torch.where(full, x, background(len(R), crop_t, thing.diameter))
    return camera_noise(cover(x, t, thing.diameter))


def random_rotations(n):
    q = F.normalize(torch.randn(n, 4), dim=1)
    w, x, y, z = q.unbind(1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)


def wrong(R, t, diameter, degrees=35., share=.18):
    """A pose that is a little wrong: turned by up to 35 degrees, and moved, too."""
    axis = F.normalize(torch.randn(len(R), 3), dim=1)
    dR = axis_angle(axis * torch.deg2rad(torch.rand(len(R), 1) * degrees))
    return dR @ R, t + torch.randn(len(R), 3) * torch.tensor([.6, .6, 1.]) * diameter * share * torch.rand(len(R), 1)


def pair(thing, Rg, tg, R, t, f):
    """What the network sees: the drawing of the guess, and the photo, both in the crop of the guess."""
    a = measured_from(draw(thing, R, t, t, f, n=16000), t, thing.diameter)
    return a, measured_from(photo(thing, Rg, tg, t, f), t, thing.diameter)


def scene(things, B):
    thing = things[np.random.randint(len(things))]
    f = np.random.uniform(550, 1100)
    t = torch.stack([torch.randn(B) * 100, torch.randn(B) * 80, torch.rand(B) * 700 + 500], 1)
    return thing, random_rotations(B), t, f


if __name__ == "__main__":
    kind, steps = sys.argv[1], int(sys.argv[2])
    only = "_scanned" if "scanned" in sys.argv else ""
    seconds = float(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].isalpha() else 1e9      # stop after so many seconds, and go on later
    things = [Thing(DATA / "objects" / f"{i:02d}.npz") for i in range(1, 22) if i != MUG]
    things = [x for x in things if not x.symmetric]                        # a bowl has no right answer: it looks the same after a turn
    scanned = len(things)
    things = things * 8 + [Invented(i) for i in range(0 if only else 300)]                # one of four things is scanned, the others are invented
    net = Judge() if kind == "judge" else Refiner()
    if kind == "judge":                                                    # the judge learns with guesses that the first network has corrected
        refiner = Refiner()
        refiner.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(DATA / "out" / f"refiner{only}.pt").items()})
        refiner.eval()
        net.compare.load_state_dict(refiner.compare.state_dict())          # it can already compare two pictures, so the judge starts with this
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.1)
    path, first, begin = DATA / "out" / f"{kind}{only}_state.pt", 0, time.time()
    if path.exists():
        s = torch.load(path)
        net.load_state_dict(s["net"]), opt.load_state_dict(s["opt"]), plan.load_state_dict(s["plan"])
        first = s["step"]
    print(f"{kind}: {count(net):,} learned numbers, {scanned} scanned things (without the mug), {len(things) - 8 * scanned} invented things, from step {first}", flush=True)
    torch.manual_seed(first), np.random.seed(first)
    log = []
    for step in range(first + 1, steps + 1):
        if kind == "refiner":
            thing, Rg, tg, f = scene(things, 32)
            R, t = wrong(Rg, tg, thing.diameter)
            a, b = pair(thing, Rg, tg, R, t, f)
            dt, dr = net(a, b)
            want_t, want_r = (tg - t) / (thing.diameter / 2), to_axis_angle(Rg @ R.transpose(1, 2))
            loss = (dt - want_t).norm(dim=1).mean() + (dr - want_r).norm(dim=1).mean()
            log.append([loss.item(), (dt - want_t).norm(dim=1).mean().item() * thing.diameter / 2, torch.rad2deg((dr - want_r).norm(dim=1)).mean().item()])
        else:
            thing, Rg, tg, f = scene(things, 4)
            K = 8
            Rk, tk = Rg.repeat_interleave(K, 0), tg.repeat_interleave(K, 0)
            which = (torch.arange(4 * K) % 4)[:, None, None]
            axis = F.normalize(torch.randn(4 * K, 3), dim=1)
            R = random_rotations(4 * K)                                    # half of the guesses start anywhere
            R = torch.where(which == 0, axis_angle(axis * torch.rand(4 * K, 1) * .4) @ Rk, R)      # some are nearly right
            own = torch.eye(3)[torch.randint(3, (4 * K,))] * (torch.rand(4 * K, 1) * 5.5 + .4)     # and some are turned around their own axis:
            R = torch.where(which == 1, Rk @ axis_angle(own), R)           # the same mug, but the handle is on another side
            t = tk + torch.randn(4 * K, 3) * thing.diameter * .1 * torch.rand(4 * K, 1)
            with torch.no_grad():                                          # the first network corrects them. Many stay wrong, but now they look good
                for _ in range(2):
                    dt, dr = refiner(*pair(thing, Rk, tk, R, t, f))
                    R, t = axis_angle(dr) @ R, t + dt * thing.diameter / 2
            a = measured_from(draw(thing, R, t, t, f, n=12000), t, thing.diameter)
            s = net(net.features(a, measured_from(photo(thing, Rk, tk, t, f), t, thing.diameter)).reshape(4, K, -1))
            p = thing.points[torch.randperm(len(thing.points))[:500]]
            far = ((p @ R.transpose(1, 2) + t[:, None]) - (p @ Rk.transpose(1, 2) + tk[:, None])).norm(dim=2).mean(1).reshape(4, K) / thing.diameter      # ADD
            better = (far[:, :, None] < far[:, None, :] * .8 - .005) & (far[:, :, None] < .3)          # i is clearly better than j
            loss = (F.relu(s[:, None, :] - s[:, :, None] + 1.) * better).sum() / better.sum().clamp(min=1)
            log.append([loss.item(), far.gather(1, s.argmax(1, keepdim=True)).mean().item() * 100, far.min(1).values.mean().item() * 100])
        opt.zero_grad(), loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step(), plan.step()
        stop = time.time() - begin > seconds
        if step % 250 == 0 or stop or step == steps:
            print(f"step {step:5d} {time.time() - begin:5.0f} s  ", np.round(np.mean(log[-250:], 0), 3), flush=True)
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), step=step), path)
        if stop:
            break
    if step == steps:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, DATA / "out" / f"{kind}{only}.pt")
