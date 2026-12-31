"""plan.py : the robot gets a picture of the goal, imagines many futures, and takes the best one.

  python plan.py            100 new tasks: push the puck to the place that the goal picture shows
  python plan.py show 3     task number 3 as a film: data/out/plan_3.png

What it needs:   torch, numpy, pillow, and data/out/table.pt (from world_model.py)
"""
import sys

import numpy as np
import torch

from table_world import HERE, draw, new_worlds, step
from world_model import load

LOOK = 10            # how many steps the robot looks ahead


def see(encoder, state):
    """a picture of the table -> the latent. This is all that the robot knows."""
    picture = torch.from_numpy(draw(state)).permute(0, 3, 1, 2)
    return encoder(picture * 2 - 1)


@torch.no_grad()
def plan(predictor, now, goal, tries=400, best=40, rounds=6):
    """the cross-entropy method: imagine many futures, keep the best ones, and try again near to them"""
    mean, width = torch.zeros(LOOK, 2), torch.ones(LOOK, 2) * 0.8
    for _ in range(rounds):
        moves = (mean + width * torch.randn(tries, LOOK, 2)).clamp(-1, 1)  # 400 plans
        z = now.expand(tries, -1)
        cost = 0
        for t in range(LOOK):
            z = predictor(z, moves[:, t])  # one step of imagination, for all plans
            cost = cost + (z - goal).abs().mean(1) * (3 if t == LOOK - 1 else 0.3)
        keep = moves[cost.topk(best, largest=False).indices]  # the best 40 plans
        mean, width = keep.mean(0), keep.std(0) + 0.05
    return mean, cost.min().item()


def tasks(n, seed=100):
    """the start, and a goal that is possible: the finger has pushed the puck there once"""
    rng = np.random.default_rng(seed)
    start, goal = [], []
    while len(start) < n:
        s = new_worlds(1, rng, near=1.0)
        g = s
        to = s[:, 2:] - s[:, :2]
        a = to / np.linalg.norm(to) + rng.normal(0, 0.35, (1, 2))
        for _ in range(9):
            g = step(g, a + rng.normal(0, 0.15, (1, 2)))
        if np.linalg.norm(g[0, 2:] - s[0, 2:]) > 0.18:                         # the puck has to move
            start.append(s), goal.append(g)
    return start, goal


def run(parts, s, g, moves=14):
    encoder, predictor = parts[:2]
    goal, path = see(encoder, g), [s]
    for _ in range(moves):
        a, _ = plan(predictor, see(encoder, s), goal)
        s = step(s, a[:1].numpy())                                             # only the first move, and then it looks and plans again
        path.append(s)
    return path


if __name__ == "__main__":
    torch.manual_seed(0)
    parts = load("table")
    if len(sys.argv) > 2:
        from PIL import Image
        k = int(sys.argv[2])
        start, goal = tasks(k + 1)
        path = run(parts, start[k], goal[k])
        Image.fromarray((np.hstack([draw(x)[0] for x in path[::2] + [goal[k]]]) * 255).astype(np.uint8)).resize((1440, 160), 0).save(HERE / f"data/out/plan_{k}.png")
        sys.exit()
    start, goal = tasks(100)
    before, after, chance = [], [], []
    rng = np.random.default_rng(1)
    for s, g in zip(start, goal):
        end = run(parts, s, g)[-1]
        r = s
        for _ in range(14):
            r = step(r, rng.uniform(-1, 1, (1, 2)))
        d = lambda x: float(np.linalg.norm(x[0, 2:] - g[0, 2:]))
        before.append(d(s)), after.append(d(end)), chance.append(d(r))
    say = lambda name, v: print(f"{name:28s} puck to goal: {np.mean(v) * 100:5.1f} cm    at the goal (less than 5 cm): {np.mean(np.array(v) < 0.05) * 100:3.0f} of 100")
    print("the table is 100 cm wide. 100 new tasks:")
    say("at the start", before), say("random moves", chance), say("with imagined futures", after)
