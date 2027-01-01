"""The best student: why a network that is perfect in the exam can still leave the road.

How to run it:   python drift.py              both networks drive on 25 roads (about 3 minutes)
                 python drift.py train        train both networks yourself first (about 5 minutes)
What you need:   numpy, scipy, torch
What you should see: the network that has only seen perfect driving is a little better in the exam,
                 but it leaves its lane on many roads. The other one stays in the lane every time.
                 In the video we do this with three pairs of networks: 35 of 75, and 75 of 75.

There is no game engine in here. We calculate the small picture of the camera (100 x 33 pixels) for every moment.
"""
import sys

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

WIDTH, HEIGHT = 100, 33                               # the small picture, in pixels
SPEED, STEP = 13.9, 0.1                               # 50 km/h, and ten pictures in every second
FOCAL, CAMERA_HEIGHT, LOOK_DOWN = 55.0, 1.3, 0.04     # our little camera: pixels, metres, radians


def make_road(r, n=1200):
    """A winding road. One point in every metre: x, y, the direction, and the curve (1 / radius)."""
    curve, i = np.zeros(n), 40
    while i < n:
        length = int(r.uniform(50, 140))
        c = r.choice([0, 1, 1, 1]) * r.uniform(-1, 1) / 55
        curve[i:i + length] = c
        i += length
    curve = np.convolve(curve, np.hanning(41) / np.hanning(41).sum(), "same")
    h = np.cumsum(curve)
    return np.stack([np.cumsum(np.cos(h)), np.cumsum(np.sin(h)), h, curve], 1)


# for every pixel of the picture: which place on the ground does it see? (metres ahead, metres to the left)
row, col = np.mgrid[0:HEIGHT, 0:WIDTH]
down, right = (row + 0.5 - HEIGHT * 0.30) / FOCAL, (col + 0.5 - WIDTH / 2) / FOCAL
slope = down * np.cos(LOOK_DOWN) + np.sin(LOOK_DOWN)
ground = slope > 0.02
ahead = np.where(ground, CAMERA_HEIGHT * (np.cos(LOOK_DOWN) - down * np.sin(LOOK_DOWN)) / np.maximum(slope, 1e-3), 0)
left = -right * np.where(ground, CAMERA_HEIGHT / np.maximum(slope, 1e-3), 0)
ground &= ahead < 90
AHEAD, LEFT = ahead[ground], left[ground]


def camera(road, tree, x, y, h, look, noise=None):
    """The picture that the camera sees from this place: grey road, bright lines, grass and sky."""
    c, s = np.cos(h), np.sin(h)
    X, Y = x + c * AHEAD - s * LEFT, y + s * AHEAD + c * LEFT
    i = np.minimum(tree.query(np.stack([X, Y], 1))[1], len(road) - 1)
    side = -np.sin(road[i, 2]) * (X - road[i, 0]) + np.cos(road[i, 2]) * (Y - road[i, 1])
    g = np.full(len(side), look["grass"])
    g[(side > -1.95) & (side < 5.45)] = look["asphalt"]
    w = 0.07 + AHEAD * 0.004
    g[abs(side + 1.75) < w] = look["line"]                            # the line on our right
    g[abs(side - 5.25) < w] = look["line"]                            # the line on the far left
    g[(abs(side - 1.75) < w) & ((i % 9) < 4)] = look["line"]          # the broken line in the middle
    g = g + look["tex"] * (np.sin(X * 1.7 + Y * 0.9) * np.sin(Y * 2.3 - X * 0.4))
    picture = np.full((HEIGHT, WIDTH), look["sky"])
    picture[ground] = g
    picture[(~ground) & (row > HEIGHT * 0.25)] = look["grass"] * 0.9
    if noise is not None:
        picture = picture + noise.normal(0, 0.03, picture.shape)
    return picture.astype(np.float32)


def make_look(r):
    """Every road has other colours."""
    a = r.uniform(0.25, 0.5)
    return dict(asphalt=a, line=a + r.uniform(0.25, 0.5), grass=a + r.uniform(-0.15, 0.12),
                sky=r.uniform(0.6, 1), tex=r.uniform(0, 0.05))


def good_driver(road, tree, x, y, h, distance=12.0):
    """A good driver looks at a point on the lane, 12 metres ahead, and steers there. The answer is a curve."""
    j = min(len(road) - 1, tree.query([x, y])[1] + int(distance))
    dx, dy = road[j, 0] - x, road[j, 1] - y
    return 2 * (-np.sin(h) * dx + np.cos(h) * dy) / (dx * dx + dy * dy)


def make_lessons(r, n, beside):
    """n pictures with the right answer. beside = 0: always perfect. beside > 0: also next to the lane, and the way back."""
    X, Y = [], []
    while len(X) < n:
        road = make_road(r, 700)
        tree, look = cKDTree(road[:, :2]), make_look(r)
        for _ in range(60):
            i = r.integers(30, 590)
            o = r.uniform(-beside, beside) if r.random() < 0.6 else 0
            q = r.uniform(-0.12, 0.12) if beside and r.random() < 0.6 else 0
            x, y, h = road[i, 0] - np.sin(road[i, 2]) * o, road[i, 1] + np.cos(road[i, 2]) * o, road[i, 2] + q
            X.append(camera(road, tree, x, y, h, look, r))
            Y.append(good_driver(road, tree, x, y, h))
    return np.stack(X[:n]), np.array(Y[:n], np.float32)


class SmallNetwork(nn.Module):
    """Picture in, steering out: 153,289 numbers."""

    def __init__(self):
        super().__init__()

        def layer(a, b, step):
            return [nn.Conv2d(a, b, 3, step, 1), nn.BatchNorm2d(b), nn.ReLU()]
        self.f = nn.Sequential(*layer(1, 16, 2), *layer(16, 24, 2), *layer(24, 32, 2), *layer(32, 32, 1),
                               nn.Flatten(), nn.Linear(32 * 5 * 13, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.f((x[:, None] - 0.5) * 3)[:, 0] / 40


def train(X, Y, seed, rounds=12):
    """Learns to give the same answer as the good driver."""
    torch.manual_seed(seed)
    net = SmallNetwork()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    X, Y = torch.from_numpy(X), torch.from_numpy(Y)
    steps = rounds * (len(X) // 64)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, steps)
    for _ in range(steps):
        b = torch.randint(len(X), (64,))
        loss = nn.functional.smooth_l1_loss(net(X[b]) * 100, Y[b] * 100, beta=0.3)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return net.eval()


def wind(r, n, strength=0.001):
    """Wind and bumps turn the car a little, all the time."""
    return np.convolve(r.normal(0, 1, n), np.ones(5) / 5 ** 0.5, "same") * strength


def really_drive(net, road, look, r, push, steps=560):
    """Now the network drives. Every mistake changes the next picture: that's a closed loop."""
    tree, i, far, k = cKDTree(road[:, :2]), 30, 0.0, 0.0
    x, y, h = road[i, 0], road[i, 1], road[i, 2]
    for n in range(steps):
        with torch.no_grad():
            answer = float(net(torch.from_numpy(camera(road, tree, x, y, h, look, r))[None])[0])
        k = 0.6 * k + 0.4 * answer if n else answer                   # the wheel can't jump
        h += SPEED * STEP * (k + push[n])
        x += SPEED * STEP * np.cos(h)
        y += SPEED * STEP * np.sin(h)
        j = tree.query([x, y])[1]
        far = max(far, abs(-np.sin(road[j, 2]) * (x - road[j, 0]) + np.cos(road[j, 2]) * (y - road[j, 1])))
        if j > len(road) - 40 or far > 6:
            break
    return far                                                        # the largest distance from the middle, in metres


if __name__ == "__main__":
    torch.set_num_threads(2)
    exam_x, exam_y = make_lessons(np.random.default_rng([0, 2]), 500, 0)
    for name, beside, text in (("perfect", 0, "only perfect driving"), ("recover", 1.6, "also the way back")):
        if "train" in sys.argv:
            _r = np.random.default_rng([0, 1])
            net = train(*make_lessons(_r, 6000, beside), seed=0)
        else:
            net = SmallNetwork()
            net.load_state_dict(torch.load(f"../data/lane_{name}.pt"))
            net.eval()
        with torch.no_grad():
            mistake = abs(net(torch.from_numpy(exam_x)).numpy() - exam_y).mean() * 1000
        stays = 0
        for q in range(25):
            r = np.random.default_rng([9, q])
            road = make_road(r, 840)
            look = make_look(r)
            stays += really_drive(net, road, look, r, push=wind(r, 560)) < 0.85
        print(f"{text:22s} mistake in the exam: {mistake:.2f} (1/km)   stays in the lane: {stays} of 25 roads", flush=True)
