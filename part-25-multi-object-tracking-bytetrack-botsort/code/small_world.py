"""A small drawn world with a known truth. So we can calculate HOTA, and take the parts of the tracker away one by one.

What it needs:   numpy, scipy, tracker.py, hota.py
What to expect:  a table for four trackers, once with a camera that stands still and once with a camera that moves;
                 the mean of 20 films with 300 pictures each. About two minutes

The rules of this world: things walk to the left and to the right. Nearer things hide the ones behind them. The more of a thing
is hidden, the lower is the score of the detector. And sometimes, the detector sees something that isn't there.
"""
import numpy as np

from hota import hota, switches
from tracker import Tracker, iou

WIDE, HIGH, PICTURES = 1280, 720, 300


def world(seed, moving):
    """Gives back, for every picture: the truth, the boxes, the scores, the looks, and how the camera moved."""
    luck = np.random.default_rng(seed)
    n = 14
    bottom = np.sort(luck.uniform(380, 700, n))                                   # further down means nearer to us
    high = 90 + (bottom - 380) * .55
    wide = high * luck.uniform(.4, .75, n)
    x, speed = luck.uniform(0, WIDE, n), luck.choice([-1, 1], n) * luck.uniform(1.2, 4.5, n)
    face = luck.normal(0, 1, (n, 32))
    face /= np.linalg.norm(face, axis=1)[:, None]
    view, out = np.eye(3), []
    for i in range(PICTURES):
        x = x + speed
        speed = np.where((x < 30) & (speed < 0) | (x > WIDE - 30) & (speed > 0), -speed, speed)
        speed = np.clip(speed + luck.normal(0, .06, n), -5, 5)
        move = np.eye(3)
        if moving:                                                                # the camera turns and shakes
            move[0, 2] = 16 * np.sin(i / 14) + luck.normal(0, 5)
            move[1, 2] = 5 * np.sin(i / 9) + luck.normal(0, 4)
        view = move @ view
        y = bottom - high / 2 + 3 * np.sin(i / 5 + np.arange(n))
        boxes = np.c_[x + view[0, 2], y + view[1, 2], wide, high]
        seen = visible(boxes)
        truth = {k: boxes[k] for k in range(n) if seen[k] > 0 and -20 < boxes[k, 0] < WIDE + 20}
        score = np.clip(.95 * seen ** .8 + luck.normal(0, .06, n), 0, .99)
        found = np.array([k for k in truth if score[k] > .1 and luck.random() > .02], int)
        given = boxes[found] + luck.normal(0, .04, (len(found), 4)) * boxes[found][:, [2, 3, 2, 3]]
        look = face[found] * seen[found][:, None] + luck.normal(0, .09, (len(found), 32))
        ghosts = luck.poisson(1.2)                                                # not there at all
        g = np.c_[luck.uniform(0, WIDE, ghosts), luck.uniform(350, 650, ghosts), luck.uniform(40, 90, (ghosts, 2))]
        look = np.r_[look, luck.normal(0, 1, (ghosts, 32))]
        out.append(dict(truth=truth, boxes=np.r_[given, g], scores=np.r_[score[found], luck.uniform(.1, .5, ghosts)],
                        looks=look / np.linalg.norm(look, axis=1)[:, None], move=move[:2]))
    return out


def visible(boxes, grid=12):
    """Which part of every box can we see? We ask 12 x 12 points in each box: is a nearer box in front of you?"""
    u = (np.arange(grid) + .5) / grid - .5
    part = np.ones(len(boxes))
    for k, (x, y, w, h) in enumerate(boxes):
        px, py = np.meshgrid(x + u * w, y + u * h)
        free = np.ones_like(px, bool)
        for a, b, c, d in boxes[k + 1:]:
            free &= (np.abs(px - a) > c / 2) | (np.abs(py - b) > d / 2)
        part[k] = free.mean()
    return part


KINDS = {"only the sure boxes": dict(two_stages=False), "+ the unsure boxes": {}, "+ the camera": {}, "+ the looks": {}}


def run(film, kind):
    tracker, answer = Tracker(**KINDS[kind]), []
    for p in film:
        out = tracker.step(p["boxes"], p["scores"], p["move"] if kind in ("+ the camera", "+ the looks") else None,
                           p["looks"] if kind == "+ the looks" else None)
        answer.append({number: box for number, box, _ in out})
    return answer


if __name__ == "__main__":
    for moving in (False, True):
        print("the camera moves" if moving else "the camera stands still")
        films = [world(s, moving) for s in range(20)]
        for kind in KINDS:
            rows = []
            for film in films:
                truth, answer = [p["truth"] for p in film], run(film, kind)
                rows.append([*hota(truth, answer), switches(truth, answer)])
            h, d, a, s = np.mean(rows, 0)
            print(f"   {kind:22s} HOTA {100 * h:4.1f}   found {100 * d:4.1f}   kept {100 * a:4.1f}   changed numbers {s:5.1f}",
                  flush=True)
