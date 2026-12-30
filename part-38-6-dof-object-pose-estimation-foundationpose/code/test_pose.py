"""test_pose.py : 61 photos of the film, and in every one of them we search from zero. How often is the answer right?

What it needs:   the same as track_pose.py
What to expect:  5 to 10 minutes

  python test_pose.py               # the network that also learned from invented things
  python test_pose.py _scanned      # the first network learned from the 13 scanned things only
"""
import json
import sys

import numpy as np
import torch

from find_pose import DATA, add, add_s, judge, load, refine
from pose import angle_between, guesses
from pose_net import Judge, Refiner
from render import Thing
from track_pose import film

if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else ""
    torch.manual_seed(0)
    thing = Thing(DATA / "objects" / "14.npz")
    refiner, judge_net, points = load(Refiner(), f"refiner{kind}.pt"), load(Judge(), "judge.pt"), thing.points[:2000]
    rows = []
    for k, (name, m, R0, t0) in enumerate(film(DATA / "film")):
        if k % 6:
            continue
        t0 = t0 + R0 @ thing.middle
        r = guesses()
        R, t = refine(refiner, thing, m, r, m.place()[None].repeat(len(r), 1))
        b = judge(judge_net, thing, m, R, t).argmax()
        a = angle_between(R, R0)
        rows.append([float(a[b]), float((t[b] - t0).norm()), add(points, R[b], t[b], R0, t0), add_s(points, R[b], t[b], R0, t0), int((a < 10).sum())])
        print(f"picture {name}: wrong by {rows[-1][0]:5.1f} degrees and {rows[-1][1]:4.1f} mm   ADD {rows[-1][2]:4.1f}   ADD-S {rows[-1][3]:4.1f}   good guesses {rows[-1][4]}", flush=True)
    v = np.array(rows)
    print(f"{len(v)} photos: right within 10 degrees: {(v[:, 0] < 10).sum()}, ADD below a tenth of the size: {(v[:, 2] < thing.diameter / 10).sum()}, in the middle {np.median(v[:, 0]):.1f} degrees and {np.median(v[:, 1]):.1f} mm")
    print(f"after five rounds, {v[:, 4].mean():.0f} of the 504 guesses are right within 10 degrees (the mean of all photos)")
    json.dump(rows, open(DATA / "out" / f"test{kind}.json", "w"))
