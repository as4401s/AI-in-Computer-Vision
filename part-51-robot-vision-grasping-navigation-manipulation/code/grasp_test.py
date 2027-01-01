"""How often does it work? 64 things, each one in 5 random places.

    python grasp_test.py dark              # eyes closed: always the middle of the table
    python grasp_test.py middle            # the middle of the thing
    python grasp_test.py shape             # two sides that lie opposite each other (grasp.py)
    python grasp_test.py again             # and if it fails, look again, up to 5 tries
    python grasp_test.py shape 1           # only one place for every thing: five times faster

What happens if the camera sits a little different than we believe? That is in servo.py.
"""
import sys
from multiprocessing import Pool
import numpy as np
from robot_world import World, SIZE, DOWN, grab, height
from grasp import height_map, plan, to_world, CELL, N

NAMES = list(SIZE)
MIDDLE = (.5, 0)


def look(w, r):
    w.move(np.array([.5, 0, .38]), DOWN, .6)
    w.step(.3)
    _, depth = w.look(noise=r, colour=False)
    return height_map(w.points(depth), MIDDLE)


def trial(a):
    name, seed, mode = a
    r = np.random.default_rng([seed, sum(map(ord, name))])
    w = World([name])
    w.put(0, .5 + r.uniform(-.07, .07), r.uniform(-.09, .09), .02, r.uniform(0, 6.28))
    w.step(.8)
    H, z = look(w, r), height(w)
    if (H > .008).sum() < 20:
        return "sees nothing"
    tried = []
    for k in range(5 if mode == "again" else 1):
        if k:
            w.grip = 255
            w.step(.3)
            H, z = look(w, r), height(w)
        if mode == "dark":
            p, angle, opening = np.array([.5, 0, .02]), 0, .08
        elif mode == "middle":
            ys, xs = np.nonzero(H > .008)
            x, y = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            top = H[int(y) - 4:int(y) + 5, int(x) - 4:int(x) + 5].max()
            p, angle, opening = np.array([(x - N / 2) * CELL + .5, (y - N / 2) * CELL, max(.006, top - .03)]), 0, .08
        else:
            G = plan(H)
            # never at the same place twice
            G = [g for g in G if all(np.linalg.norm((to_world(g, MIDDLE) - q)[:2]) > .012 or abs(((g[3] - t + np.pi / 2) % np.pi) - np.pi / 2) > .3 for q, t in tried)]
            if not G:
                return "no place"
            p, angle, opening = to_world(G[0], MIDDLE), G[0][3], G[0][4]
            p[2] = max(p[2], .004)
            tried.append((p, angle))
        grab(w, p, angle, opening)
        if height(w) - z > .1:
            return "in the hand"
    return "lost"


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "shape"
    places = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    jobs = [(name, seed, mode) for seed in range(places) for name in NAMES]
    with Pool() as pool:
        R = pool.map(trial, jobs, chunksize=4)
    good = R.count("in the hand")
    print(f"{mode}: {good} of {len(R)} = {good / len(R) * 100:.0f} %", {k: R.count(k) for k in sorted(set(R))})
