"""A masked autoencoder, the idea of MAE: hide 75 percent of a photo, and let the network paint the rest.

What it does : trains a small encoder that sees only 36 of 144 patches, and a small decoder that paints all of them
What it needs: torch, numpy, opencv-python, STL-10 (load_stl10.py). Without a graphics card, about half an hour
Run          : python code/masked.py
"""
import math
import sys

import cv2
import numpy as np
import torch
from torch import nn

from load_stl10 import DATA, names, photos
from small_vit import SIZE, Block, SmallViT, clock, describe, neighbours, positions, ready


class Decoder(nn.Module):
    """Puts the visible tokens back on their seats, fills the holes with one learned token, and paints pixels."""

    def __init__(self, width=96, depth=2):
        super().__init__()
        self.width = width
        self.enter = nn.Linear(128, width)
        self.hole = nn.Parameter(torch.zeros(1, 1, width))
        self.blocks = nn.Sequential(*[Block(width, 4) for _ in range(depth)])
        self.paint = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, SIZE * SIZE * 3))

    def forward(self, tokens, keep, total):
        side = int(math.sqrt(total))
        seats = self.hole.expand(len(tokens), total, -1).clone()
        seats.scatter_(1, keep[:, :, None].expand(-1, -1, self.width), self.enter(tokens).to(seats.dtype))
        return self.paint(self.blocks(seats + positions(side, side, self.width)))


def patches(x):
    """A photo as a table: one row of 192 numbers for every patch."""
    n, c, h, w = x.shape
    return x.view(n, c, h // SIZE, SIZE, w // SIZE, SIZE).permute(0, 2, 4, 3, 5, 1).reshape(n, -1, SIZE * SIZE * c)


def hide(n, total, share=0.75):
    """Choose the visible patches by chance. Returns their numbers, and a table with 1 for every hidden patch."""
    keep = torch.rand(n, total).argsort(dim=1)[:, :round(total * (1 - share))]
    return keep, torch.ones(n, total).scatter(1, keep, 0)


def masked_loss(painted, real, hidden):
    """The mean squared error, but only for the hidden patches."""
    error = ((painted - real) ** 2).mean(dim=2)
    return (error * hidden).sum() / hidden.sum()


if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 30
    torch.manual_seed(0)
    x = torch.from_numpy(photos("unlabeled"))
    encoder, decoder = SmallViT(), Decoder()
    print(f"encoder {sum(p.numel() for p in encoder.parameters()):,} weights, decoder {sum(p.numel() for p in decoder.parameters()):,} weights")
    step = torch.optim.AdamW([*encoder.parameters(), *decoder.parameters()], 1e-3, weight_decay=0.05)
    start, seen, losses = clock(), 0, []
    while clock() - start < 60 * minutes:
        for i in torch.randperm(len(x)).split(256)[:-1]:
            done = min(1, (clock() - start) / (60 * minutes))
            step.param_groups[0]["lr"] = 2e-3 * min(1, seen / 10_000) * (0.5 + 0.5 * math.cos(math.pi * done))
            photo = ready(x[i])
            if torch.rand(1) < 0.5:
                photo = photo.flip(3)
            keep, hidden = hide(len(i), 144)
            with torch.autocast("cpu", torch.bfloat16):
                painted = decoder(encoder(photo, keep)[:, 1:], keep, 144)
            loss = masked_loss(painted.float(), patches(photo), hidden)
            step.zero_grad()
            loss.backward()
            step.step()
            seen += len(i)
            losses.append(loss.item())
            if done == 1:
                break
        print(f"{seen:9,} photos, {(clock() - start) / 60:5.1f} minutes, loss {sum(losses[-70:]) / len(losses[-70:]):.3f}", flush=True)
    torch.save({"encoder": encoder.state_dict(), "decoder": decoder.state_dict()}, DATA.parent / "masked.pt")

    # Paint twelve photos that the network has never seen: visible part, painted photo, real photo
    test_x = torch.from_numpy(photos("test"))
    pick = test_x[torch.arange(12) * 37 + 5]
    keep, hidden = hide(12, 144)
    with torch.no_grad():
        painted = decoder(encoder(ready(pick), keep)[:, 1:], keep, 144)
    real, h = patches(ready(pick)), hidden[:, :, None]
    rows = []
    for table in (real * (1 - h), painted * h + real * (1 - h), real):
        t = table.view(12, 12, 12, SIZE, SIZE, 3).permute(0, 1, 3, 2, 4, 5).reshape(12, 96, 96, 3)
        rows.append(np.concatenate(list(t.numpy()), axis=1))
    sheet = np.clip((np.concatenate(rows) * 0.25 + 0.45) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(DATA.parent / "masked.png"), sheet[:, :, ::-1])
    print("saved data/masked.png")
    train_x = torch.from_numpy(photos("train"))
    train_y, test_y = [torch.from_numpy(names(n)) for n in ("train", "test")]
    print(f"20 nearest neighbours: right for {neighbours(describe(encoder, train_x), train_y, describe(encoder, test_x), test_y):.1f} % of 8,000 photos")
