"""Contrastive learning, the idea of SimCLR: two pieces of the same photo belong together, all other photos don't.

What it does : trains a small Vision Transformer without any names, and tests it with the 20 nearest neighbours
What it needs: torch, numpy, STL-10 (load_stl10.py). Without a graphics card, about half an hour
Run          : python code/contrastive.py
"""
import math
import sys

import torch
from torch import nn
from torch.nn import functional as F

from load_stl10 import DATA, names, photos
from small_vit import SmallViT, clock, crops, describe, neighbours


def info_nce(a, b, temperature=0.2):
    """InfoNCE: a[i] and b[i] come from the same photo. Every other pair in the table is a stranger."""
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    table = a @ b.T / temperature
    partner = torch.arange(len(a))
    return (F.cross_entropy(table, partner) + F.cross_entropy(table.T, partner)) / 2


if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 30
    torch.manual_seed(0)
    x = torch.from_numpy(photos("unlabeled"))
    model = SmallViT()
    head = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 64))
    weights = [*model.parameters(), *head.parameters()]
    step = torch.optim.AdamW(weights, 1e-3, weight_decay=0.05)
    start, seen, losses = clock(), 0, []
    while clock() - start < 60 * minutes:
        for i in torch.randperm(len(x)).split(256)[:-1]:
            done = min(1, (clock() - start) / (60 * minutes))
            step.param_groups[0]["lr"] = 1e-3 * min(1, seen / 10_000) * (0.5 + 0.5 * math.cos(math.pi * done))
            with torch.autocast("cpu", torch.bfloat16):
                a, b = [head(model(crops(x[i], 64, 0.2, 1.0))[:, 1:].mean(dim=1)) for _ in range(2)]
            loss = info_nce(a.float(), b.float())
            step.zero_grad()
            loss.backward()
            step.step()
            seen += len(i)
            losses.append(loss.item())
            if done == 1:
                break
        print(f"{seen:7,} photos, {(clock() - start) / 60:5.1f} minutes, loss {sum(losses[-70:]) / len(losses[-70:]):.2f}", flush=True)
    torch.save(model.state_dict(), DATA.parent / "contrastive.pt")
    train_x, test_x = [torch.from_numpy(photos(n)) for n in ("train", "test")]
    train_y, test_y = [torch.from_numpy(names(n)) for n in ("train", "test")]
    print(f"20 nearest neighbours: right for {neighbours(describe(model, train_x), train_y, describe(model, test_x), test_y):.1f} % of 8,000 photos")
