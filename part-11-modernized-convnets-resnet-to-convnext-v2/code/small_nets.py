"""Small networks that train without a graphics card, and one training loop for all of them. The other scripts use this file."""
import math
import time

import torch
from torch import nn

from blocks import Bottleneck, ConvNeXtBlock, InvertedResidual, LayerNorm, count


class SmallConvNet(nn.Module):
    """Three stages: 24 x 24, 12 x 12 and 6 x 6 places. The blocks can be from ResNet, MobileNet or ConvNeXt-V2."""

    def __init__(self, kind="convnext", widths=(40, 80, 160), depths=(2, 2, 4), grn=True, kernel=7):
        super().__init__()
        make = {"resnet": lambda c: Bottleneck(c, c // 2), "mobilenet": lambda c: InvertedResidual(c, 4),
                "convnext": lambda c: ConvNeXtBlock(c, kernel, grn)}[kind]
        layers, before = [nn.Conv2d(3, widths[0], 4, stride=4), LayerNorm(widths[0])], widths[0]      # the patchify stem
        for width, depth in zip(widths, depths):
            if width != before:
                layers += [LayerNorm(before), nn.Conv2d(before, width, 2, stride=2)]                  # half as wide and high
            layers += [make(width) for _ in range(depth)]
            before = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.LayerNorm(before), nn.Linear(before, 10))

    def forward(self, x):
        return self.head(self.body(x).mean(dim=(2, 3)))                                               # the mean over all places


class SmallViT(nn.Module):
    """A small Vision Transformer: patches of 8 x 8 pixels, and every patch looks at every other patch (video 12 explains it)."""

    def __init__(self, dim=128, depth=5, heads=4, size=96, patch=8):
        super().__init__()
        self.cut = nn.Conv2d(3, dim, patch, stride=patch)
        self.place = nn.Parameter(torch.randn(1, (size // patch) ** 2, dim) * 0.02)
        block = nn.TransformerEncoderLayer(dim, heads, 4 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(block, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 10))

    def forward(self, x):
        x = self.cut(x).flatten(2).transpose(1, 2) + self.place
        return self.head(self.body(x).mean(dim=1))


def tensor(x):
    """Photos as PyTorch wants them: colour first, numbers from -1 to 1."""
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 127.5 - 1


def right(model, x, y):
    """Right answers in percent."""
    model.eval()
    with torch.no_grad():
        return 100 * torch.cat([model(p).argmax(dim=1) for p in x.split(200)]).eq(y).float().mean().item()


def train(model, x, y, epochs, batch=64, rate=0.002, log=None):
    """AdamW, a short warm-up, smaller and smaller steps. The photos are mirrored and moved by up to 8 pixels."""
    optimiser = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.05)
    steps, start = epochs * math.ceil(len(x) / batch), time.time()
    plan = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda i: min(1, (i + 1) / (0.1 * steps)) * 0.5 * (1 + math.cos(math.pi * i / steps)))
    for epoch in range(epochs):
        model.train()
        total = 0
        for pick in torch.randperm(len(x)).split(batch):
            photos = x[pick]
            mirror = torch.rand(len(photos)) < 0.5
            photos[mirror] = photos[mirror].flip(3)
            photos = torch.roll(photos, tuple(torch.randint(-8, 9, (2,)).tolist()), dims=(2, 3))
            loss = nn.functional.cross_entropy(model(photos), y[pick], label_smoothing=0.1)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            plan.step()
            total += loss.item() * len(pick)
        if log:
            log(epoch + 1, total / len(x), time.time() - start)
    return model
