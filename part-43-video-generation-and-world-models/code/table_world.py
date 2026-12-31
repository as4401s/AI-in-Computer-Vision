"""table_world.py : a tiny world. A table seen from above, a robot finger, and a puck that it can push.

  python table_world.py        writes data/out/table.png: eight small films of random moves

The world gives only pictures: 64 x 64 pixels with 3 colours. The network never sees the positions.
What it needs:   numpy, pillow
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
FINGER, PUCK, STEP = 0.045, 0.085, 0.07          # two radii, and how far the finger moves in one step (the table is 1 wide)
BASE = np.array([0.5, -0.12])                    # the foot of the robot arm, above the upper edge of the table
yy, xx = np.meshgrid((np.arange(64) + 0.5) / 64, (np.arange(64) + 0.5) / 64, indexing="ij")


def new_worlds(n, rng, near=0.5):
    """n tables: finger and puck at random places. Returns the state: finger x, y, puck x, y."""
    puck = rng.uniform(0.2, 0.8, (n, 2))
    finger = rng.uniform(0.08, 0.92, (n, 2))
    close = rng.random(n) < near                 # often the finger starts near to the puck, so that something happens
    angle = rng.uniform(0, 2 * np.pi, n)
    finger[close] = (puck + 0.17 * np.stack([np.cos(angle), np.sin(angle)], 1))[close]
    apart(finger, puck, move="finger")
    return np.concatenate([np.clip(finger, 0.05, 0.95), puck], 1)


def apart(finger, puck, move="puck"):
    """finger and puck cannot be in the same place: one of them is moved away along the line between them"""
    gap = puck - finger
    dist = np.linalg.norm(gap, axis=1, keepdims=True) + 1e-9
    push = np.clip(FINGER + PUCK - dist, 0, None) * gap / dist
    if move == "puck":
        puck += push
    else:
        finger -= push


def step(state, action):
    """one step: the finger moves by action * STEP (action from -1 to 1), and pushes the puck if it touches it"""
    finger, puck = state[:, :2].copy(), state[:, 2:].copy()
    for _ in range(4):                           # four small steps, so that the finger cannot jump over the puck
        finger = np.clip(finger + np.clip(action, -1, 1) * STEP / 4, 0.05, 0.95)
        apart(finger, puck)
        puck = np.clip(puck, 0.09, 0.91)
        apart(finger, puck, move="finger")       # a puck at the edge holds the finger
    return np.concatenate([finger, puck], 1)


def disc(state_xy, radius):
    d = np.sqrt((xx[None] - state_xy[:, 0, None, None]) ** 2 + (yy[None] - state_xy[:, 1, None, None]) ** 2)
    return np.clip((radius - d) * 64 + 0.5, 0, 1)[..., None]


def bar(a, b, width):
    """a thick line from a to b"""
    ab = b - a
    t = ((xx[None] - a[:, 0, None, None]) * ab[:, 0, None, None] + (yy[None] - a[:, 1, None, None]) * ab[:, 1, None, None]) / ((ab ** 2).sum(1) + 1e-9)[:, None, None]
    t = np.clip(t, 0, 1)
    d = np.sqrt((xx[None] - a[:, 0, None, None] - t * ab[:, 0, None, None]) ** 2 + (yy[None] - a[:, 1, None, None] - t * ab[:, 1, None, None]) ** 2)
    return np.clip((width - d) * 64 + 0.5, 0, 1)[..., None]


def draw(state):
    """the picture of every table: n x 64 x 64 x 3, numbers from 0 to 1"""
    n = len(state)
    finger, puck = state[:, :2], state[:, 2:]
    p = np.tile(np.array([0.78, 0.62, 0.43]) * (1 - 0.06 * ((xx * 8).astype(int) % 2))[..., None], (n, 1, 1, 1))     # wooden boards
    for shape, colour in ((disc(puck + 0.012, PUCK), (0.35, 0.27, 0.18)), (disc(puck, PUCK), (0.12, 0.55, 0.35)), (disc(puck, PUCK * 0.5), (0.95, 0.95, 0.9)),
                          (bar(np.tile(BASE, (n, 1)), finger, 0.018), (0.30, 0.33, 0.40)), (disc(finger, FINGER), (0.90, 0.25, 0.15))):
        p = p * (1 - shape) + shape * np.array(colour)
    return p.astype(np.float32)


def play(n, steps, rng):
    """random play: nobody tells the finger what to do. Returns pictures n x (steps+1) x 64 x 64 x 3 and actions n x steps x 2"""
    s = new_worlds(n, rng)
    a = rng.normal(0, 0.7, (n, 2))
    states, actions = [s], []
    for _ in range(steps):
        a = 0.7 * a + rng.normal(0, 0.55, (n, 2))                                           # the moves are smooth and random
        to = s[:, 2:] - s[:, :2]
        a = np.where((rng.random(n) < 0.15)[:, None], 1.3 * to / np.linalg.norm(to, axis=1, keepdims=True), a)     # sometimes: towards the puck
        s = step(s, a)
        states.append(s)
        actions.append(np.clip(a, -1, 1))
    states = np.stack(states, 1)
    return draw(states.reshape(-1, 4)).reshape(n, steps + 1, 64, 64, 3), np.stack(actions, 1).astype(np.float32), states


if __name__ == "__main__":
    from PIL import Image
    films, actions, states = play(8, 9, np.random.default_rng(0))
    out = HERE / "data/out"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.vstack([np.hstack(f) for f in films]) * 255).astype(np.uint8)).resize((1280, 1024), 0).save(out / "table.png")
    print("films:", films.shape, " moves:", actions.shape)
    print("in", int((np.abs(np.diff(states[..., 2:], axis=1)).sum(-1) > 1e-6).sum()), "of", 8 * 9, "steps the puck was pushed")
