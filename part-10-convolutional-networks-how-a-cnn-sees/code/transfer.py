"""Transfer learning: ten names, with only 100 photos for every name.

What it does : trains ResNet-18 in three ways with the same 1,000 small photos of CIFAR-10:
               from zero, with a new head only, and fine-tuned
What it needs: numpy, torch, torchvision. Downloads ResNet-18 (45 MB) and CIFAR-10 in the first run. About fifteen minutes
               without a graphics card
What to expect: from zero, the network is wrong for most of the photos. With transfer learning, it is far better,
               and fine-tuning is the best way
Run          : python code/transfer.py
"""
import math

import numpy as np
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from load_cifar import load

SIZE = 128


def prepare(x):
    """Small photos become larger, and get the number range that ResNet-18 knows."""
    x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255
    x = nn.functional.interpolate(x, size=SIZE, mode="bicubic", align_corners=False)
    mean, spread = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    return (x - mean[None, :, None, None]) / spread[None, :, None, None]


def some(x, y, n, start=0):
    """n photos of every name, from position "start" on."""
    pick = np.concatenate([np.where(y == name)[0][start:start + n] for name in range(10)])
    return prepare(x[pick]), torch.from_numpy(y[pick]).long()


def build(way):
    """The same network with three different starts."""
    if way == "from zero":
        model = resnet18(weights=None)
        model.fc = nn.Linear(512, 10)
        return model, torch.optim.Adam(model.parameters(), lr=0.001)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    body = list(model.parameters())
    model.fc = nn.Linear(512, 10)
    if way == "new head only":
        for p in body:
            p.requires_grad = False
        return model, torch.optim.Adam(model.fc.parameters(), lr=0.001)
    body = [p for name, p in model.named_parameters() if not name.startswith("fc")]
    return model, torch.optim.Adam([{"params": model.fc.parameters(), "lr": 0.01},       # normal steps for the new head
                                    {"params": body, "lr": 0.001}])                       # ten times smaller steps for the body


def train(model, optimiser, x, y, body_learns, epochs=8, batch=32):
    """The usual training loop. Half of the photos are mirrored, and the steps get smaller and smaller (part 9)."""
    steps = epochs * math.ceil(len(x) / batch)
    smaller = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda i: 0.5 * (1 + math.cos(math.pi * i / steps)))
    for epoch in range(epochs):
        model.train(body_learns)
        for pick in torch.randperm(len(x)).split(batch):
            photos = x[pick]
            mirror = torch.rand(len(photos)) < 0.5
            photos[mirror] = photos[mirror].flip(3)
            loss = nn.functional.cross_entropy(model(photos), y[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            smaller.step()


def right(model, x, y):
    """Right answers in percent."""
    model.eval()
    with torch.no_grad():
        return 100 * torch.cat([model(p).argmax(dim=1) for p in x.split(100)]).eq(y).float().mean().item()


if __name__ == "__main__":
    x, y, x_test, y_test = load()
    x, y = some(x, y, 100)
    x_test, y_test = some(x_test, y_test, 200, start=100)       # the first 100 were used to choose the learning rates
    print("photos to learn from:", len(x), "  new photos:", len(x_test))
    for way in ("from zero", "new head only", "fine-tuned"):
        torch.manual_seed(0)
        model, optimiser = build(way)
        learn = sum(p.numel() for p in model.parameters() if p.requires_grad)
        train(model, optimiser, x, y, body_learns=way != "new head only")
        print(f"{way:14s} {learn:>10,} weights learn   right for {right(model, x_test, y_test):.1f} % of the new photos", flush=True)
