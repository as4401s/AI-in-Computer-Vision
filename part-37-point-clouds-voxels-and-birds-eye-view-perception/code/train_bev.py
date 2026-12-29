"""train_bev.py : three small networks draw a map from above: with cameras only, with the laser only, and with both.

What it needs:   torch, numpy, and the samples that prepare.py makes from PandaSet (about 300 MB)
What to expect:  half an hour to one hour for every network on a laptop or desktop with Python

  python prepare.py            # once: downloads and prepares the streets
  python train_bev.py cameras
  python train_bev.py laser
  python train_bev.py both
"""
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from lift_splat import DATA, SIZE, StreetMap, count

TEST = ["043", "119", "158", "101", "023", "078", "064"]        # these streets are never used for training
NIGHT = ["078", "064"]


def load(path):
    """One moment of one street."""
    d = np.load(path)
    height = np.unpackbits(d["bev"]).reshape(10, SIZE, SIZE).astype(np.float32)       # the laser in ten layers
    laser = np.concatenate([height, d["it"][None].astype(np.float32) / 255])          # and how bright the points are
    return dict(photos=torch.tensor(d["F"].astype(np.float32) / 32).permute(0, 2, 1).reshape(6, -1, 22, 40),
                lens=torch.tensor(d["K"]), cam=torch.tensor(d["E"]), laser=torch.tensor(laser),
                car=torch.tensor(np.unpackbits(d["car"]).reshape(SIZE, SIZE).astype(np.float32)),
                road=torch.tensor(d["road"].astype(np.int64)), distance=torch.tensor(d["dep"].astype(np.int64)))


def turned(picture, angle):
    """Turn a map around the car. Every training step sees the street from another direction."""
    c, s = np.cos(angle), np.sin(angle)
    grid = F.affine_grid(torch.tensor([[[c, s, 0], [-s, c, 0]]], dtype=torch.float32), (1, 1, SIZE, SIZE), align_corners=False)
    return F.grid_sample(picture[None], grid, mode="nearest", align_corners=False)[0]


def mistake(out, scores, car, road, distance):
    """What we want: the cars, the road, and (as a hint) the distance that the laser saw in every patch."""
    loss = F.binary_cross_entropy_with_logits(out[0, 0], car, pos_weight=torch.tensor(2.5))
    seen = road > 0
    loss = loss + .4 * F.binary_cross_entropy_with_logits(out[0, 1][seen], (road[seen] == 1).float())
    if scores is not None:
        known = (distance >= 2) & (distance < 50)
        loss = loss + .1 * F.cross_entropy(scores.permute(0, 2, 3, 1)[known], distance[known] - 2)
    return loss


@torch.no_grad()
def test(net, files, shift=None):
    """IoU for the cars: the common area divided by the whole area."""
    net.eval()
    common = whole = 0
    for path in files:
        s = load(path)
        out, _ = net(s["photos"], s["lens"], shift(s["cam"]) if shift else s["cam"], s["laser"])
        found, true = out[0, 0].sigmoid() > .5, s["car"] > .5
        common, whole = common + int((found & true).sum()), whole + int((found | true).sum())
    net.train()
    return common / max(whole, 1)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "cameras"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2600
    torch.manual_seed(0), np.random.seed(0)
    files = sorted((DATA / "samples").glob("*.npz"))
    train = [f for f in files if f.name[:3] not in TEST]
    hidden = [f for f in files if f.name[:3] in TEST and int(f.name[4:6]) % 10 == 5]
    net = StreetMap(cameras=name != "laser", laser=name != "cameras")
    print(f"{name}: {count(net):,} learned numbers, {len(train)} moments for training, {len(hidden)} from {len(TEST)} other streets for the test", flush=True)
    best = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, 2e-3, total_steps=steps)
    memory = {}
    start, mean = time.time(), 0
    for step in range(1, steps + 1):
        for _ in range(3):                                                 # three moments per step
            path = train[np.random.randint(len(train))]
            s = memory.get(path) or load(path)
            angle = np.random.uniform(-np.pi, np.pi)
            car, road = turned(s["car"][None], angle)[0], turned(s["road"][None].float(), angle)[0].long()
            out, scores = net(s["photos"], s["lens"], s["cam"], turned(s["laser"], angle), angle)
            loss = mistake(out, scores, car, road, s["distance"]) / 3
            loss.backward()
            mean += loss.item()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        best.step(), best.zero_grad(), plan.step()
        if step % 200 == 0 or step == steps:
            print(f"step {step:5d} {time.time() - start:6.0f} s   mistake {mean / 200:.3f}   IoU of the cars on new streets {test(net, hidden):.3f}", flush=True)
            mean = 0
            torch.save(net.state_dict(), DATA / "out" / f"{name}.pt")
    day = [f for f in hidden if f.name[:3] not in NIGHT]
    night = [f for f in hidden if f.name[:3] in NIGHT]
    result = dict(day=test(net, day), night=test(net, night))
    print(name, {k: round(v, 3) for k, v in result.items()})
    json.dump(result, open(DATA / "out" / f"{name}.json", "w"))
