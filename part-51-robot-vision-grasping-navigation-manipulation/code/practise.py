"""The robot practises all alone: random places, random turns. Did the thing stay in the hand? Then a small network learns from these tries.

    python practise.py                     # 20 things that it has never seen: random, our rule, and the network
    python practise.py test 1              # the same, only one place for every thing (faster)
    python practise.py learn               # trains the network again from 8,448 tries (about 1 minute)
    python practise.py try 5               # 5 new random tries for every thing in the training set, and how many worked
"""
import glob, os, sys
from multiprocessing import Pool
import cv2
import numpy as np
import torch
import torch.nn as nn
from robot_world import World, SIZE, DOWN, grab, height, mj
from grasp import height_map, plan, to_world, CELL, N

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "..", "data", "practice")
MIDDLE = (.5, 0)
PATCH, FIELD = 48, .0025                                           # a small depth picture around a place: 48 x 48 fields, 12 x 12 cm
order = np.random.default_rng(51).permutation(len(SIZE))
NEW = [list(SIZE)[i] for i in order[:20]]                          # 20 things only for the test
KNOWN = [list(SIZE)[i] for i in order[20:]]                        # 44 things to practise with


def scene(name, r):
    """one thing in a random place, seen from above"""
    w = World([name])
    w.put(0, .5 + r.uniform(-.07, .07), r.uniform(-.09, .09), .02, r.uniform(0, 6.28))
    w.step(.8)
    w.move(np.array([.5, 0, .38]), DOWN, .6)
    w.step(.3)
    _, depth = w.look(noise=r, colour=False)
    return w, height_map(w.points(depth), MIDDLE)


def patch(H, p, angle):
    """turn the map so that the fingers close from left and right, cut out 12 x 12 cm, and measure every height from the finger tips"""
    c, s = np.cos(angle), np.sin(angle)
    a = (np.arange(PATCH) - PATCH / 2 + .5) * FIELD
    X, Y = np.meshgrid(a, a)
    u = ((p[0] + c * X - s * Y - MIDDLE[0]) / CELL + N / 2).astype(np.float32)
    v = ((p[1] + s * X + c * Y - MIDDLE[1]) / CELL + N / 2).astype(np.float32)
    return np.clip(cv2.remap(H.astype(np.float32), u, v, cv2.INTER_LINEAR) - p[2], -.05, .05)


def guesses(H, r, n):
    """n random ideas: a point on the thing, a turn, and how deep the fingers go"""
    ys, xs = np.nonzero(H > .008)
    k = r.integers(0, len(xs), n)
    x = (xs[k] + r.normal(0, 4, n) - N / 2) * CELL + MIDDLE[0]
    y = (ys[k] + r.normal(0, 4, n) - N / 2) * CELL + MIDDLE[1]
    z = np.maximum(.004, H[ys[k], xs[k]] - r.uniform(.004, .045, n))
    return np.stack([x, y, z], 1), r.uniform(0, np.pi, n)


def save(w):
    return w.d.qpos.copy(), w.d.qvel.copy(), w.goal.copy(), w.d.ctrl.copy(), w.grip


def load(w, S):
    """back to the same scene, as if nothing had happened"""
    mj.mj_resetData(w.m, w.d)
    w.d.qpos[:], w.d.qvel[:], w.d.ctrl[:] = S[0], S[1], S[3]
    w.goal, w.grip = S[2].copy(), S[4]
    mj.mj_forward(w.m, w.d)


def practise(a):
    """k random tries with one thing. Gives the small depth pictures and the answers"""
    name, seed, k = a
    r = np.random.default_rng([seed, 7, sum(map(ord, name))])
    w, H = scene(name, r)
    if (H > .008).sum() < 20:
        return [], []
    S, z = save(w), height(w)
    P, T = guesses(H, r, k)
    X, Y = [], []
    for p, angle in zip(P, T):
        load(w, S)
        grab(w, p, angle, .08)
        X.append(patch(H, p, angle))
        Y.append(height(w) - z > .1)
    return X, Y


def network():
    """171,137 numbers. In: 48 x 48 heights. Out: how likely is it that the thing stays in the hand?"""
    return nn.Sequential(
        nn.Conv2d(1, 16, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Dropout(.3), nn.Linear(64 * 36, 64), nn.ReLU(), nn.Linear(64, 1))


def learn(seed, rounds=14):
    D = np.load(os.path.join(FOLDER, "tries.npz"))
    X = torch.tensor(D["X"].astype(np.float32) / 127 * .05)[:, None] * 20
    Y, names = torch.tensor(D["Y"].astype(np.float32)), D["name"]
    torch.manual_seed(seed)
    unseen = np.random.default_rng(seed).permutation(sorted(set(names)))[:6]
    v = np.isin(names, unseen)                                     # six things are only there to check
    A, B = X[~v], Y[~v]
    m = network()
    o = torch.optim.AdamW(m.parameters(), 1.5e-3, weight_decay=1e-2)
    plan_ = torch.optim.lr_scheduler.OneCycleLR(o, 3e-3, total_steps=rounds * (len(A) // 64 + 1))
    for _ in range(rounds):
        m.train()
        P = torch.randperm(len(A))
        for i in range(0, len(A), 64):
            b = P[i:i + 64]
            x = A[b]
            if torch.rand(1) < .5: x = x.flip(3)                   # left and right finger are the same
            if torch.rand(1) < .5: x = x.flip(2)
            x = x + torch.randn(len(x), 1, 1, 1) * .02 + torch.randn_like(x) * .02
            loss = nn.functional.binary_cross_entropy_with_logits(m(x)[:, 0], B[b])
            o.zero_grad()
            loss.backward()
            o.step()
            plan_.step()
    m.eval()
    with torch.no_grad():
        right = ((m(X[v])[:, 0] > 0) == (Y[v] > .5)).float().mean().item()
    print(f"network {seed}: {len(A)} tries, and {right * 100:.0f} % right answers for 6 things that it has never seen", flush=True)
    return m


def choose(mode, H, r, nets, n=400):
    """where do we grab? Random, with our rule, or the best of 400 ideas in the eyes of the network"""
    if mode == "rule":
        G = plan(H)
        if not G:
            return None
        p = to_world(G[0], MIDDLE)
        p[2] = max(p[2], .004)
        return p, G[0][3], G[0][4]
    P, T = guesses(H, r, n)
    if mode == "random":
        return P[0], T[0], .08
    X = torch.tensor(np.array([patch(H, p, t) for p, t in zip(P, T)], np.float32))[:, None] * 20
    with torch.no_grad():
        k = int(torch.stack([torch.sigmoid(m(X)[:, 0]) for m in nets]).mean(0).argmax())
    return P[k], T[k], .08


def test(a):
    name, seed = a
    torch.set_num_threads(1)
    nets = []
    for f in sorted(glob.glob(os.path.join(FOLDER, "net*.pt"))):
        m = network()
        m.load_state_dict(torch.load(f))
        nets.append(m.eval())
    w, H = scene(name, np.random.default_rng([seed, 99, sum(map(ord, name))]))
    S, z, o = save(w), height(w), {}
    for mode in ("random", "rule", "network"):
        load(w, S)
        c = choose(mode, H, np.random.default_rng([seed, 3]), nets)
        if c is None:
            o[mode] = False
            continue
        grab(w, *c)
        o[mode] = bool(height(w) - z > .1)
    return o


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "test"
    if what == "learn":
        print(f"{sum(p.numel() for p in network().parameters()):,} numbers")
        for s in range(3):
            torch.save(learn(s).state_dict(), os.path.join(FOLDER, f"net{s}.pt"))
    elif what == "try":
        k = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        with Pool() as pool:
            R = pool.map(practise, [(name, 1000, k) for name in KNOWN], chunksize=2)
        Y = np.concatenate([y for _, y in R])
        print(len(Y), "random tries,", f"{Y.mean() * 100:.0f} % stayed in the hand")
    else:
        places = int(sys.argv[2]) if len(sys.argv) > 2 else 5
        with Pool() as pool:
            R = pool.map(test, [(name, s) for s in range(places) for name in NEW], chunksize=2)
        print(f"{len(NEW)} new things, {len(R)} tries:", {k: f"{sum(o[k] for o in R) / len(R) * 100:.0f} %" for k in R[0]})
