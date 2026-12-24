"""Train a small PointNet, a network that reads points in any order.

What it does : makes 8,000 simulated things (cars, people, poles and trees) the way a LiDAR would see them,
               trains a small network, tests it on 1,200 new ones, and then tries it on groups of points
               from a real street
What it needs: numpy and torch
What to expect: about 99.9 % on the simulated test; on the real street all four cars are right, and a litter
               bin is called a person, because the network knows only four answers
Run          : python code/train_pointnet.py            (a few minutes on an ordinary laptop)
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DATA = Path(__file__).resolve().parent.parent / "data"
NAMES = ["car", "person", "pole", "tree"]
N = 256                                                 # points for each thing
rng = np.random.default_rng(0)


# --- 1. Simple shapes. Each function returns points on the surface and the direction that they face -----------
def box(n, center, size):
    size = np.array(size, float)
    area = np.array([size[1] * size[2], size[0] * size[2], size[0] * size[1]])
    face = rng.choice(3, n, p=area / area.sum())
    p = (rng.random((n, 3)) - 0.5) * size
    side = rng.choice([-1, 1], n)
    p[np.arange(n), face] = side * size[face] / 2
    facing = np.zeros((n, 3))
    facing[np.arange(n), face] = side
    return p + np.array(center), facing


def tube(n, foot, radius, height):
    a, h = rng.random(n) * 2 * np.pi, rng.random(n) * height
    p = np.stack([radius * np.cos(a), radius * np.sin(a), h], 1)
    return p + np.array(foot), np.stack([np.cos(a), np.sin(a), 0 * a], 1)


def ball(n, center, radius):
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d * np.array(radius) * rng.uniform(0.55, 1.0, (n, 1)) + np.array(center), d


def make(kind):
    """One simulated thing: put shapes together, turn it, and keep only what a LiDAR would see."""
    if kind == 0:                                       # car: a long box with a smaller box on top
        length, width, height = rng.uniform(4, 5.4), rng.uniform(1.7, 2.0), rng.uniform(1.4, 1.9)
        low, cabin = height * rng.uniform(0.5, 0.62), length * rng.uniform(0.35, 0.62)
        top = box(750, (rng.uniform(-0.12, 0.08) * length, 0, 0.25 + low + (height - low) / 2), (cabin, width * 0.86, height - low))
        keep = rng.random(750) > rng.uniform(0.3, 0.9)  # the windows let the laser through
        parts = [box(1500, (0, 0, 0.25 + low / 2), (length, width, low)), (top[0][keep], top[1][keep])]
    elif kind == 1:                                     # person: body, head, two legs, two arms
        h, step = rng.uniform(1.5, 1.95), rng.uniform(0, 0.3)
        parts = [box(500, (0, 0, h * 0.66), (0.28, 0.46, h * 0.36)), ball(200, (0, 0, h * 0.93), (0.11, 0.1, 0.13)),
                 tube(300, (step / 2, 0.11, 0), 0.08, h * 0.48), tube(300, (-step / 2, -0.11, 0), 0.08, h * 0.48),
                 tube(200, (0.03, 0.3, h * 0.45), 0.05, h * 0.36), tube(200, (-0.03, -0.3, h * 0.45), 0.05, h * 0.36)]
    elif kind == 2:                                     # pole: one long tube
        parts = [tube(1500, (0, 0, 0), rng.uniform(0.06, 0.2), rng.uniform(2.5, 7))]
    else:                                               # tree: a trunk and six clouds of leaves
        h = rng.uniform(3.5, 7)
        parts = [tube(250, (0, 0, 0), rng.uniform(0.08, 0.2), h * 0.5)]
        parts += [ball(260, (rng.uniform(-1, 1) * h * 0.16, rng.uniform(-1, 1) * h * 0.16, h * rng.uniform(0.5, 0.85)),
                       np.array([1, 1, 0.8]) * h * rng.uniform(0.1, 0.2)) for _ in range(6)]
    p, facing = np.concatenate([a for a, _ in parts]), np.concatenate([b for _, b in parts])
    a = rng.random() * 2 * np.pi
    turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    p, facing = p @ turn.T, facing @ turn.T
    d = rng.uniform(6, 28)                              # the LiDAR stands d metres away, 1.9 m above the road
    eye = np.array([d, 0, 1.9])
    seen = ((eye - p) * facing).sum(1) > 0              # it sees only the side that faces it
    if kind == 3:
        seen |= rng.random(len(p)) < 0.4                # leaves let some light through
    p = p[seen]
    p = p[(p[:, 2] > rng.uniform(0.2, 0.5)) & (p[:, 2] < rng.choice([9, 3.5]))]
    far, step = np.hypot(p[:, 0] - d, p[:, 1]), np.tan(np.radians(42.8 / 128))
    p[:, 2] = 1.9 + np.tan(np.round(np.arctan2(p[:, 2] - 1.9, far) / step) * step) * far    # rows of the beams
    return p + rng.normal(0, 0.02, p.shape)


def prepare(p):
    """Take 256 points, move their middle to zero, and make the numbers small."""
    p = p[rng.choice(len(p), N, replace=len(p) < N)]
    return ((p - p.mean(0)) / 2.5).astype(np.float32)


# --- 2. The network ----------------------------------------------------------------------------------------------
class PointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.each = nn.Sequential(nn.Linear(3, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):                               # x: [things, points, 3]
        x = self.each(x)                                # every point goes alone through the same layers
        x = x.max(dim=1).values                         # the clever step: keep the largest number over all points
        return self.head(x)


if __name__ == "__main__":
    label, label_test = np.arange(8000) % 4, np.arange(1200) % 4
    x = torch.tensor(np.stack([prepare(make(k)) for k in label]))
    x_test = torch.tensor(np.stack([prepare(make(k)) for k in label_test]))
    y, y_test = torch.tensor(label), torch.tensor(label_test)
    torch.manual_seed(0)
    network = PointNet()
    print("first layer:", sum(p.numel() for p in network.each[0].parameters()), "parameters")
    print("network    :", sum(p.numel() for p in network.parameters()), "parameters")

    # --- 3. Training, like in video 1: guess, measure the error, change the weights a little --------------------------
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    for epoch in range(25):
        for part in torch.randperm(len(x)).split(64):
            loss = nn.functional.cross_entropy(network(x[part]), y[part])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 6 == 0:
            right = (network(x_test).argmax(1) == y_test).float().mean()
            print(f"round {epoch + 1:2d}: loss {loss.item():.3f}, simulated test {100 * right:.1f} %")

    # --- 4. The order does not matter -------------------------------------------------------------------------------------
    network.eval()
    mixed = x_test[:1][:, torch.randperm(N)]
    print("same answer after mixing the points:", torch.allclose(network(x_test[:1]), network(mixed), atol=1e-5))

    # --- 5. Real groups of points from the street ---------------------------------------------------------------------------
    for name, points in np.load(DATA / "street_groups.npz").items():
        with torch.no_grad():
            tries = torch.stack([network(torch.tensor(prepare(points))[None])[0] for _ in range(5)])
        score = torch.softmax(tries.mean(0), 0)
        print(f"{name:10s} -> {NAMES[int(score.argmax())]:6s} {100 * float(score.max()):3.0f} %")
