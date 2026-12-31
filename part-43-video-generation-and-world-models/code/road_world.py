"""road_world.py : another tiny world. A street seen from above, our car, and a ball that rolls onto the road.

  python road_world.py        writes data/out/road.png: eight small films

The world gives only pictures. The car can do one thing: drive faster or brake (action from -1 to 1).
What it needs:   numpy, pillow
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
ACTIONS = 1
yy, xx = np.meshgrid((np.arange(64) + 0.5) / 64, (np.arange(64) + 0.5) / 64, indexing="ij")
CAR_W, CAR_L, BALL = 0.055, 0.10, 0.045          # half width and half length of the car, radius of the ball
LANE = 0.63                                      # the car drives in this lane, from the bottom to the top


def new_worlds(n, rng):
    """state: car y, car speed, ball x, ball y, ball speed x. The speeds are per step."""
    s = np.zeros((n, 5))
    s[:, 0] = rng.uniform(0.80, 0.95, n)
    s[:, 1] = rng.uniform(0.02, 0.07, n)
    side = rng.integers(0, 2, n) * 2 - 1
    s[:, 2] = np.where(side > 0, rng.uniform(-0.05, 0.25, n), rng.uniform(0.80, 1.05, n))
    s[:, 3] = rng.uniform(0.15, 0.65, n)
    s[:, 4] = side * rng.uniform(0.02, 0.06, n)
    return s


def step(s, a):
    """the action changes the speed of the car. The ball keeps rolling."""
    s = s.copy()
    s[:, 1] = np.clip(s[:, 1] + 0.015 * np.clip(a[:, 0], -1, 1), 0, 0.08)
    s[:, 0] -= s[:, 1]
    s[:, 2] += s[:, 4]
    return s


def crash(s):
    dx = np.clip(np.abs(s[:, 2] - LANE) - CAR_W, 0, None)
    dy = np.clip(np.abs(s[:, 3] - s[:, 0]) - CAR_L, 0, None)
    return np.hypot(dx, dy) < BALL


def box(cx, cy, w, h):
    """a filled rectangle with soft edges"""
    dx, dy = np.abs(xx[None] - cx[:, None, None]) - w, np.abs(yy[None] - cy[:, None, None]) - h
    return np.clip(0.5 - np.maximum(dx, dy) * 64, 0, 1)[..., None]


STREET = np.full((64, 64, 3), 0.36)                                  # asphalt
STREET[(xx < 0.2) | (xx > 0.8)] = (0.62, 0.60, 0.56)                 # two pavements
STREET[(np.abs(xx - 0.2) < 0.012) | (np.abs(xx - 0.8) < 0.012)] = (0.85, 0.85, 0.82)
STREET[(np.abs(xx - 0.44) < 0.01) & ((yy * 8).astype(int) % 2 == 0)] = (0.95, 0.95, 0.9)


def draw(s):
    """the picture of every street: n x 64 x 64 x 3, numbers from 0 to 1"""
    n = len(s)
    p = np.tile(STREET, (n, 1, 1, 1))
    lane = np.full(n, LANE)
    ball = np.sqrt((xx[None] - s[:, 2, None, None]) ** 2 + (yy[None] - s[:, 3, None, None]) ** 2)
    for shape, colour in ((box(lane, s[:, 0], CAR_W, CAR_L), (0.16, 0.42, 0.85)), (box(lane, s[:, 0] - 0.035, CAR_W * 0.75, 0.02), (0.75, 0.88, 0.98)), (box(lane, s[:, 0] + 0.055, CAR_W * 0.75, 0.014), (0.75, 0.88, 0.98)),
                          (np.clip((BALL - ball) * 64 + 0.5, 0, 1)[..., None], (0.95, 0.25, 0.15))):
        p = p * (1 - shape) + shape * np.array(colour)
    return p.astype(np.float32)


def play(n, steps, rng):
    """random driving. One picture does not show how fast something moves, so the network always sees two: this moment, and one step before.
    Returns pictures n x (steps+1) x 64 x 64 x 6, actions n x steps x 1, states"""
    s = new_worlds(n, rng)
    a = rng.normal(0, 0.8, (n, 1))
    states, actions = [s], []
    for _ in range(steps + 1):
        a = np.clip(0.8 * a + rng.normal(0, 0.5, (n, 1)), -1, 1)
        s = step(s, a)
        states.append(s)
        actions.append(a)
    states = np.stack(states, 1)
    p = draw(states.reshape(-1, 5)).reshape(n, steps + 2, 64, 64, 3)
    return np.concatenate([p[:, 1:], p[:, :-1]], -1), np.stack(actions[1:], 1).astype(np.float32), states[:, 1:]


if __name__ == "__main__":
    from PIL import Image
    films, actions, states = play(8, 9, np.random.default_rng(1))
    out = HERE / "data/out"
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.vstack([np.hstack(f[..., :3]) for f in films]) * 255).astype(np.uint8)).resize((1280, 1024), 0).save(out / "road.png")
    print("films:", films.shape, " actions:", actions.shape, " with a crash:", int(crash(states.reshape(-1, 5)).reshape(8, 10).any(1).sum()), "of 8")
