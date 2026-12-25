"""A small Vision Transformer, random crops, and a simple test. All three ways of learning in this folder use them.

What it needs: torch, numpy
"""
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

SIZE = 8                                                                       # patches of 8 x 8 pixels


def positions(rows, cols, width):
    """Fixed positions from sine and cosine: one half for the row, one half for the column. They work for every size."""
    speed = 1 / 100 ** (torch.arange(width // 4) / (width // 4))
    r, c = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
    r, c = r.flatten()[:, None] * speed, c.flatten()[:, None] * speed
    return torch.cat([r.sin(), r.cos(), c.sin(), c.cos()], dim=1)


class Block(nn.Module):
    """One transformer block from video 12: talk together, then think alone."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.proj = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x):
        n, t, w = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        shares = (q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1])).softmax(dim=-1)
        x = x + self.proj((shares @ v).transpose(1, 2).reshape(n, t, w))
        return x + self.mlp(self.norm2(x))


class SmallViT(nn.Module):
    """Patches, a class token, and a few blocks. `keep` says which patches the network is allowed to see."""

    def __init__(self, width=128, depth=5, heads=4):
        super().__init__()
        self.width = width
        self.cut = nn.Conv2d(3, width, SIZE, SIZE)
        self.first = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        self.blocks = nn.Sequential(*[Block(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)

    def forward(self, x, keep=None):
        x = self.cut(x)
        rows, cols = x.shape[2:]
        x = x.flatten(2).transpose(1, 2) + positions(rows, cols, self.width)
        if keep is not None:
            x = x.gather(1, keep[:, :, None].expand(-1, -1, self.width))        # only the visible patches
        return self.norm(self.blocks(torch.cat([self.first.expand(len(x), -1, -1), x], dim=1)))


def clock():
    """Seconds of pure computing time, so that other programs don't change the result."""
    return time.process_time() / torch.get_num_threads()


def ready(photos):
    """Numbers from 0 to 255 become numbers around zero."""
    return (photos.float() / 255 - 0.45) / 0.25


def crops(photos, size, small, large):
    """A random piece of every photo: `small` to `large` of the area, sometimes mirrored, with other colours."""
    n = len(photos)
    side = (torch.rand(n) * (large - small) + small).sqrt()
    x, y = [(torch.rand(n) * 2 - 1) * (1 - side) for _ in range(2)]
    mirror = (torch.rand(n) < 0.5).float() * 2 - 1
    move = torch.stack([torch.stack([side * mirror, 0 * side, x], 1), torch.stack([0 * side, side, y], 1)], 1)
    out = F.grid_sample(ready(photos), F.affine_grid(move, (n, 3, size, size), align_corners=False), align_corners=False, padding_mode="border")
    colour, light, contrast = [torch.rand(n, c, 1, 1) for c in (3, 1, 1)]
    out = (out * (0.6 + 0.8 * contrast) * (0.8 + 0.4 * colour)) + (light - 0.5) * 0.8
    grey = (torch.rand(n, 1, 1, 1) < 0.2).float()
    return out * (1 - grey) + out.mean(dim=1, keepdim=True) * grey


@torch.no_grad()
def describe(model, photos):
    """One list of numbers for every photo: the mean of all patch tokens, with the length one."""
    model.eval()
    z = torch.cat([model(ready(p))[:, 1:].mean(dim=1) for p in photos.split(250)])
    model.train()
    return F.normalize(z - z.mean(dim=0), dim=1)


def neighbours(train_z, train_y, test_z, test_y, k=20):
    """The test: look for the 20 most similar photos with a name, and let them vote. In percent."""
    near = torch.cat([(z @ train_z.T).topk(k).indices for z in test_z.split(1000)])
    votes = F.one_hot(train_y[near], int(train_y.max()) + 1).sum(dim=1)
    return 100 * (votes.argmax(dim=1) == test_y).float().mean().item()
