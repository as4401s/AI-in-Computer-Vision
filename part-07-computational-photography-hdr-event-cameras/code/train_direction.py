"""Does a network need the time of the events? Two small networks try to see in which direction a digit slides.

What it does: digits slide in one of eight directions in front of a simulated event camera. Sometimes the digit is brighter
than the background, sometimes darker. One network gets all events in one picture, the other one gets a voxel grid with five boxes.
What it needs: numpy, torch. Input: data/digits.npz. Time: one to two minutes on an ordinary laptop.
What to expect: about 78 % with one picture, and more than 99 % with five boxes. All mistakes of the first one are exactly the opposite direction.
The exact numbers change a little from computer to computer.
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path(__file__).resolve().parents[1] / "data"
digits = torch.tensor(np.load(DATA / "digits.npz")["images"]).float() / 255
rng = np.random.RandomState(0)
torch.manual_seed(0)
SIZE, STEPS = 48, 21
DIRECTIONS = np.array([(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], np.float32)
DIRECTIONS /= np.linalg.norm(DIRECTIONS, axis=1, keepdims=True)

def slide(n):
    """n digits slide by 9 pixels in 100 ms. Returns the events in 20 slices of 5 ms, and the direction (0 to 7)"""
    picture = F.pad(digits[rng.randint(0, len(digits), n)][:, None], (10, 10, 10, 10))
    label = rng.randint(0, 8, n)
    contrast = torch.tensor(np.where(rng.rand(n) < 0.5, 1.4, -1.4), dtype=torch.float32)[:, None, None, None]    # bright or dark digit
    start = torch.tensor(rng.uniform(-6, 6, (n, 2)), dtype=torch.float32)
    way = torch.tensor(DIRECTIONS[label])
    film = []
    for i in range(STEPS):
        place = start + way * (i / (STEPS - 1) - 0.5) * 9
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0] = theta[:, 1, 1] = 1
        theta[:, :, 2] = -place * 2 / SIZE
        film.append(F.grid_sample(picture, F.affine_grid(theta, (n, 1, SIZE, SIZE), align_corners=False), align_corners=False) * contrast)
    film = torch.cat(film, 1)
    C, memory, slices = 0.25, film[:, 0].clone(), []
    for i in range(1, STEPS):
        messages = torch.trunc((film[:, i] - memory) / C)          # how many messages, with their sign
        memory += messages * C
        slices.append(messages)
    return torch.stack(slices, 1), torch.tensor(label)

def boxes(events, B):
    """one picture for B = 1, a voxel grid for B > 1 (every slice is shared between its two nearest boxes)"""
    if B == 1:
        return events.sum(1, keepdim=True)
    s = (torch.arange(20) + 0.5) / 20 * (B - 1)
    return torch.stack([(events * (1 - (s - b).abs()).clamp(min=0)[None, :, None, None]).sum(1) for b in range(B)], 1)

train, test = [slide(500) for _ in range(20)], [slide(500) for _ in range(4)]
for B in (1, 5):
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(B, 16, 5, 2, 2), nn.ReLU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
                        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 8))
    optimiser = torch.optim.AdamW(net.parameters(), 3e-3)
    data = [(boxes(e, B), label) for e, label in train]
    for epoch in range(12):
        optimiser.param_groups[0]["lr"] = 3e-3 * (1 - epoch / 12) + 1e-4
        for e, label in data:
            for i in torch.randperm(500).view(-1, 100):
                loss = F.cross_entropy(net(e[i]), label[i])
                optimiser.zero_grad(); loss.backward(); optimiser.step()
    with torch.no_grad():
        answer = torch.cat([net(boxes(e, B)).argmax(1) for e, _ in test])
    truth = torch.cat([label for _, label in test])
    right, line = (answer == truth).float().mean(), ((answer - truth) % 4 == 0).float().mean()
    print(f"{B} box{'es' if B > 1 else ''}: right {100 * right:.1f} %, right or exactly the opposite {100 * line:.1f} %")
