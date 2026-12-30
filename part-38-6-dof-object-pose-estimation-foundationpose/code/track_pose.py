"""track_pose.py : follow the mug through a whole film. We search only once, and then we only correct.

In every new picture, the last pose is the first guess. One or two rounds of "draw, compare, correct" are enough,
because the mug has moved only a little. So the 504 guesses are not needed anymore.

What it needs:   the same as find_pose.py, and a film with a depth camera in data/film (see data/README.md)
What to expect:  the mistake in every second of the film, and data/out/track.json
"""
import json
import sys
import time

import numpy as np
import torch
from PIL import Image

from find_pose import DATA, Moment, add, add_s, judge, load, refine
from pose import angle_between, guesses
from pose_net import Judge, Refiner
from render import Thing


def film(folder):
    """The pictures one after the other, with the true pose that people measured."""
    truth = json.load(open(folder / "truth.json"))
    for name in sorted(truth):
        d = truth[name]
        depth = np.array(Image.open(folder / f"{name}.png")) * .1
        yield name, Moment(Image.open(folder / f"{name}.jpg"), depth, np.array(d["K"]).reshape(3, 3), d["box"]), torch.tensor(d["R"]).float().reshape(3, 3), torch.tensor(d["t"]).float()


if __name__ == "__main__":
    thing = Thing(DATA / "objects" / "14.npz")
    refiner, judge_net = load(Refiner(), "refiner.pt"), load(Judge(), "judge.pt")
    torch.manual_seed(0)                                                    # the drawings use random points: like this, everybody gets the same result
    points, R, out, start = thing.points[:2000], None, {}, time.time()
    for name, m, R0, t0 in film(DATA / (sys.argv[1] if len(sys.argv) > 1 else "film")):
        t0 = t0 + R0 @ thing.middle
        if R is None:                                                       # the first picture: search
            r = guesses()
            r, t = refine(refiner, thing, m, r, m.place()[None].repeat(len(r), 1))
            best = judge(judge_net, thing, m, r, t).argmax()
            R, t, start = r[best:best + 1], t[best:best + 1], time.time()
        else:                                                               # all others: only correct
            R, t = refine(refiner, thing, m, R, t, rounds=2)
        out[name] = dict(R=R[0].flatten().tolist(), t=t[0].tolist(), degrees=float(angle_between(R[0], R0)), mm=float((t[0] - t0).norm()),
                         add=add(points, R[0], t[0], R0, t0), add_s=add_s(points, R[0], t[0], R0, t0))
        if len(out) % 30 == 1:
            print(f"picture {name}: wrong by {out[name]['degrees']:4.1f} degrees and {out[name]['mm']:4.1f} mm", flush=True)
    seconds = time.time() - start
    v = {k: np.array([o[k] for o in out.values()]) for k in ("degrees", "mm", "add", "add_s")}
    print(f"{len(out)} pictures, {seconds / (len(out) - 1) * 1000:.0f} ms per picture")
    print("in the middle:", ", ".join(f"{k} {np.median(a):.1f}" for k, a in v.items()), "  the worst picture:", ", ".join(f"{k} {a.max():.1f}" for k, a in v.items()))
    print(f"ADD below a tenth of the size ({thing.diameter / 10:.1f} mm): {(v['add'] < thing.diameter / 10).mean():.0%} of the pictures")
    json.dump(out, open(DATA / "out" / "track.json", "w"))
