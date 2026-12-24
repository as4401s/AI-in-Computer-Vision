"""Trains two small networks that read digits. The only difference: normal max pooling, or max pooling with a blur.

What it does: trains both on 8,000 digits, moves 2,000 test digits to 14 places, and counts how often the answer stays the same.
What it needs: numpy, torch. Input: data/digits.npz. Time: a few minutes on an ordinary laptop.
What to expect: both have 24,170 parameters. The network with the blur gives the same answer far more often.
The exact numbers change a little from computer to computer.
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA = Path(__file__).resolve().parents[1] / "data"
d = np.load(DATA / "digits.npz")
X = F.pad(torch.tensor(d["images"]).float()[:, None] / 255, (10, 10, 10, 10))      # a black border, so that the digit can move
Y = torch.tensor(d["labels"]).long()
n = len(X) - 2000

class BlurPool(nn.Module):
    """max pooling that blurs before it throws pixels away"""
    def __init__(self, channels):
        super().__init__()
        k = torch.tensor([1., 2., 1.])
        k = k[:, None] * k / 16
        self.register_buffer("k", k.repeat(channels, 1, 1, 1))

    def forward(self, x):
        x = F.max_pool2d(x, 2, stride=1)
        x = F.pad(x, (1, 1, 1, 1), mode="replicate")
        return F.conv2d(x, self.k, stride=2, groups=len(self.k))

x = torch.rand(1, 16, 32, 32)
print(BlurPool(16)(x).shape)

def network(blur):
    """three blocks of convolution and pooling, then the mean of every channel, then ten scores"""
    layers, before = [], 1
    for channels in (16, 32, 64):
        layers += [nn.Conv2d(before, channels, 3, padding=1), nn.BatchNorm2d(channels), nn.ReLU()]
        layers += [BlurPool(channels) if blur else nn.MaxPool2d(2)]
        before = channels
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 10))

PLACES = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 1), (2, 2), (3, 3), (5, 3), (6, 1)]
for blur in (False, True):
    torch.manual_seed(1)
    net = network(blur)
    epochs, size = 6, 128
    steps = epochs * (n // size)
    optimiser = torch.optim.AdamW(net.parameters(), 2e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 6e-3, total_steps=steps)
    for epoch in range(epochs):
        order = torch.randperm(n)
        for i in range(n // size):
            j = order[i * size:(i + 1) * size]
            loss = F.cross_entropy(net(X[j]), Y[j])
            optimiser.zero_grad(); loss.backward(); optimiser.step(); schedule.step()
    net.eval()
    with torch.no_grad():
        answers = torch.stack([net(torch.roll(X[n:], (dy, dx), (2, 3))).argmax(1) for dx, dy in PLACES])
    same = (answers == answers[0]).all(0).float().mean()
    print("with blur:" if blur else "normal:   ", sum(p.numel() for p in net.parameters()), "parameters,",
          f"right {100 * (answers == Y[n:]).float().mean():.1f} %, always the same answer {100 * same:.1f} %")
