"""drive.py : a car sees a ball on the street. It imagines three futures, and takes the fastest one without a crash.

  python drive.py             300 new streets: with imagination, and without
  python drive.py show 7      street number 7: the three futures as pictures, data/out/drive_7.png

What it needs:   torch, numpy, pillow, and data/out/road.pt (from world_model.py)
"""
import sys

import numpy as np
import torch

from road_world import HERE, crash, draw, new_worlds, step
from world_model import load

LOOK, SAFE = 12, 0.02                                    # 12 steps ahead. A future is safe if the chance of a crash is under 2 %
FUTURES = {"faster": 1.0, "keep the speed": 0.0, "brake": -1.0}


def see(encoder, before, now):
    """two pictures -> the latent. With only one, nobody could know how fast the ball is"""
    x = np.concatenate([draw(now), draw(before)], -1)
    return encoder(torch.from_numpy(x).permute(0, 3, 1, 2) * 2 - 1)


@torch.no_grad()
def imagine(parts, z, action):
    """drive on for LOOK steps, only in the latent. Returns all the latents, and for each street: how sure is a crash?"""
    encoder, predictor, painter, reader = parts
    dream, worst = [z], torch.zeros(len(z))
    for _ in range(LOOK):
        z = predictor(z, torch.full((len(z), 1), action))
        dream.append(z)
        worst = torch.maximum(worst, torch.sigmoid(reader(z)[:, 0]))       # the small reader: does this z look like a crash?
    return dream, worst


def choose(parts, z):
    """the fastest future that looks safe. If none of them does, brake."""
    action = torch.full((len(z),), -1.0)
    for a in (0.0, 1.0):                                                   # the faster one wins if both are safe
        _, worst = imagine(parts, z, a)
        action[worst < SAFE] = a
    return action[:, None].numpy()


def drive(parts, start, steps=18, mode="imagine"):
    before, now = start, step(start, np.zeros((len(start), 1)))
    hit = crash(now)
    for _ in range(steps):
        a = choose(parts, see(parts[0], before, now)) if mode == "imagine" else np.full((len(now), 1), float(mode))
        before, now = now, step(now, a)
        hit |= crash(now)
    return hit, start[:, 0] - now[:, 0]


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    parts = load("road")
    streets = new_worlds(300, np.random.default_rng(900))
    streets = streets[~crash(streets)]
    if len(sys.argv) > 2:
        from PIL import Image
        s = streets[int(sys.argv[2])][None]
        now = step(s, np.zeros((1, 1)))
        z, rows = see(parts[0], s, now), []
        for name, a in FUTURES.items():
            dream, worst = imagine(parts, z, a)
            true = [now]
            for _ in range(LOOK):
                true.append(step(true[-1], np.full((1, 1), a)))
            print(f"{name:16s} chance of a crash in the dream: {worst.item() * 100:5.1f} %    really: {'crash' if any(crash(t)[0] for t in true) else 'no crash'}")
            rows += [np.hstack([draw(t)[0] for t in true]), np.hstack([parts[2](q)[0].permute(1, 2, 0).clamp(0, 1).numpy() for q in dream])]
        Image.fromarray((np.vstack(rows) * 255).astype(np.uint8)).resize((64 * (LOOK + 1) * 2, 64 * 6 * 2), 0).save(HERE / f"data/out/drive_{sys.argv[2]}.png")
        sys.exit()
    right = total = 0
    z = see(parts[0], streets, step(streets, np.zeros((len(streets), 1))))
    for a in FUTURES.values():
        now, real = step(streets, np.zeros((len(streets), 1))), np.zeros(len(streets), bool)
        for _ in range(LOOK):
            now = step(now, np.full((len(now), 1), a))
            real |= crash(now)
        right += int(((imagine(parts, z, a)[1].numpy() > 0.5) == real).sum())
        total += len(real)
    print(f"{len(streets)} new streets. The dream says crash or no crash, and it is right in {right} of {total} futures ({right / total * 100:.0f} %)")
    for name, mode in (("keeps its speed", 0), ("drives faster", 1), ("always brakes", -1), ("imagines three futures", "imagine")):
        hit, way = drive(parts, streets, mode=mode)
        print(f"{name:24s} crashes: {hit.sum():3d} of {len(hit)}    way: {way.mean() * 23:4.1f} m")
