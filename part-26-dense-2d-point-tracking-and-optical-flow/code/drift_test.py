"""Which way follows a point for a long time? A test with ten films of a robot, where the truth is known.

What it needs:   torch, torchvision, opencv-python, dm-tree, einshape; clips.py fetches 187 MB (TAP-Vid RGB-Stacking, CC BY 4.0)
What to expect:  a table: how many pixels is the point away from the truth, 1 to 200 pictures after the start?
                 About forty minutes on two processor cores. The answers for every film are saved in data/results

Three ways:
1. Lucas-Kanade from picture to picture, and always go on from the last answer
2. RAFT from picture to picture, and always add the arrow to the last answer
3. BootsTAPIR: all pictures together
We only ask for the pictures in which the point can be seen. The films are 256 x 256 pixels large.
"""
import cv2
import numpy as np

from clips import DATA, TEST, robot
from point_model import Points
from raft_flow import Raft

LATER = (1, 5, 10, 25, 50, 100, 200)


def chain(film, start, step):
    """Follow points from picture to picture. start: rows of [picture, x, y]. step(old, new, places) -> new places."""
    out = np.full((len(start), len(film), 2), np.nan)
    now = np.full((len(start), 2), np.nan)
    for i in range(len(film)):
        if i:
            alive = np.isfinite(now[:, 0])
            if alive.any():
                now[alive] = step(film[i - 1], film[i], now[alive])
        begins = start[:, 0] == i
        now[begins] = start[begins, 1:]
        out[:, i] = now
    return out


def lucas_kanade(old, new, places):
    old, new = cv2.cvtColor(old, cv2.COLOR_RGB2GRAY), cv2.cvtColor(new, cv2.COLOR_RGB2GRAY)
    there, found, _ = cv2.calcOpticalFlowPyrLK(old, new, places[:, None].astype(np.float32), None, winSize=(21, 21), maxLevel=4)
    return np.clip(np.where(found == 1, there[:, 0], places), 0, 255)


class Arrows:
    """RAFT gives one arrow for every pixel. We read the arrow at the place of the point."""
    def __init__(self):
        self.raft = Raft()

    def __call__(self, old, new, places):
        flow = self.raft(old[:, :, ::-1], new[:, :, ::-1])
        x, y = places[:, 0].astype(np.float32)[None], places[:, 1].astype(np.float32)[None]
        arrow = cv2.remap(flow, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]
        return np.clip(places + arrow, 0, 255)


if __name__ == "__main__":
    tap, arrows, rows, sight = Points(), Arrows(), [], []
    for n in TEST:
        film, truth, hidden = robot(n)
        truth = truth * 256
        begin = np.array([np.argmin(h) for h in hidden])                      # the first picture in which we see the point
        start = np.c_[begin, truth[np.arange(len(begin)), begin]]
        file = DATA / f"results/robot_{n:02d}.npz"
        if file.exists():                                                     # already done: take the saved answers
            saved = np.load(file)
            ways, seen = [saved[k] for k in ("lk", "raft", "tap")], saved["seen"]
        else:
            ways = [chain(film, start, lucas_kanade), chain(film, start, arrows)]
            places, seen = tap(film, start)
            ways.append(places)
            np.savez_compressed(file, start=start, lk=ways[0], raft=ways[1], tap=ways[2], seen=seen)
        for p in range(len(start)):
            after = np.arange(begin[p] + 1, len(film))
            sight += list(seen[p, after] == ~hidden[p, after])
            for i in after[~hidden[p, after]]:
                rows.append([i - begin[p], hidden[p, begin[p]:i].any(), *[np.linalg.norm(w[p, i] - truth[p, i]) for w in ways]])
        print(f"film {n} is ready", flush=True)
    rows = np.array(rows)
    np.save(DATA / "results/drift.npy", rows.astype(np.float32))
    print("\npictures later      how many points   Lucas-Kanade        RAFT  BootsTAPIR   (half of the points are closer than this, in pixels)")
    for k in LATER:
        r = rows[np.abs(rows[:, 0] - k) <= max(0, k // 20)]
        print(f"{k:14d} {len(r):22d} {np.median(r[:, 2]):14.1f} {np.median(r[:, 3]):11.1f} {np.median(r[:, 4]):11.1f}")
    for name, r in (("all pictures", rows), ("after the point was hidden once", rows[rows[:, 1] == 1])):
        good = 100 * (r[:, 2:] < 4).mean(0)
        print(f"{name}: less than 4 pixels away: Lucas-Kanade {good[0]:.0f} percent, RAFT {good[1]:.0f}, BootsTAPIR {good[2]:.0f}")
    print(f"BootsTAPIR says 'I can see it' or 'it is hidden' correctly in {100 * np.mean(sight):.0f} percent of the pictures")
