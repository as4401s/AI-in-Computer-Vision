"""Covariate shift: a small network copies a perfect driver, and then it has to drive alone.

The teacher always drives in the middle of the lane. The network learns: if you see this (offset, direction, curve), steer like
that. Then it drives alone, makes a tiny mistake, and sees something that was never in its examples. In the second part, the
teacher also shows how to come back from the side. The network is the same.

What it needs:   numpy, torch. About five minutes without a graphics card.
How to run it:   python learner_driver.py
"""
import numpy as np
import torch

SPEED, DT = 12.0, 0.1                    # 12 metres per second, ten decisions per second
LANE = 1.7                               # more than 1.7 metres to the side, and the car is out of its lane


def road(rng, n=400):
    """How strongly does the road bend? 40 seconds of soft curves."""
    x = np.arange(n)
    return sum(rng.uniform(-1, 1) * .012 * np.sin(2 * np.pi * x / rng.uniform(60, 200) + rng.uniform(0, 6)) for _ in range(3))


def teacher(offset, direction, bend):
    """The perfect driver: follow the curve, and steer against every offset."""
    return bend - .05 * offset - .35 * direction


def drive(driver, bend, rng, offset=0.0, wind=0.0):
    """Drive one road. Gives back what the driver saw, what the teacher would do, and the offset in metres."""
    direction, seen = 0.0, []
    for t in range(len(bend)):
        view = [offset, direction, bend[t], bend[min(t + 5, len(bend) - 1)]]
        steer = driver(view)
        seen.append((view, teacher(offset, direction, bend[t]), offset))
        direction += (np.clip(steer, -.15, .15) - bend[t]) * SPEED * DT
        offset += np.sin(direction) * SPEED * DT + rng.normal(0, wind)
        if abs(offset) > 6:
            break
    return seen


def learn(X, Y, steps=3000):
    """A small network: four numbers in, one number (the steering) out."""
    torch.manual_seed(0)
    mean, spread, size = X.mean(0), X.std(0) + 1e-9, Y.std()
    net = torch.nn.Sequential(torch.nn.Linear(4, 64), torch.nn.Tanh(), torch.nn.Linear(64, 64), torch.nn.Tanh(), torch.nn.Linear(64, 1))
    x, y = torch.tensor((X - mean) / spread, dtype=torch.float32), torch.tensor(Y[:, None] / size, dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(steps):
        i = torch.randint(len(x), (256,))
        loss = ((net(x[i]) - y[i]) ** 2).mean()
        opt.zero_grad(), loss.backward(), opt.step()
    return lambda view: float(net(torch.tensor((np.array(view) - mean) / spread, dtype=torch.float32)).detach()[0]) * size


if __name__ == "__main__":
    for name, mistakes in (("the teacher only shows the middle", False), ("the teacher also shows the way back", True)):
        out = []
        for seed in range(10):                                     # ten drivers, and each one learns from other roads
            rng, X, Y = np.random.default_rng(seed), [], []
            for _ in range(20):                                    # 20 roads, 40 seconds each
                bend, first = road(rng), rng.uniform(-1.5, 1.5) if mistakes else rng.normal(0, .02)
                for view, steer, _ in drive(lambda v: teacher(*v[:3]), bend, rng, first, .12 if mistakes else .004):
                    X.append(view), Y.append(steer + rng.normal(0, .002))          # nobody steers perfectly
            driver, test = learn(np.array(X), np.array(Y)), np.random.default_rng(7)
            out.append(sum(max(abs(o) for _, _, o in drive(driver, road(test), test, 0.0, .02)) > LANE for _ in range(100)))
        print(f"{name:36s} leaves the lane in {sum(out)} of 1000 drives   (for each of the ten drivers: {[int(v) for v in out]})", flush=True)
