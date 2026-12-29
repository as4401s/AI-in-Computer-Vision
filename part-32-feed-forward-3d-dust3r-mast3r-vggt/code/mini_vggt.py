"""mini_vggt.py : a very small network with alternating attention, trained from zero on toy rooms.

What it needs:   numpy, torch
What to expect:  about half an hour of training on a small computer, then the mean error for photo 1, 2 and 3.
                 "python mini_vggt.py alone" trains the same network without global attention.

A toy room has a colourful floor and three boxes. Three cameras look at it from three random sides.
The network gets the three tiny pictures (32 x 24 pixels), and must say for every pixel where it is,
as the first camera sees it. This is a pointmap.
"""
import sys
import time

import numpy as np
import torch
from torch import nn

H, W, PATCH, VIEWS = 24, 32, 4, 3                       # a picture has 6 x 8 = 48 squares
DIM, DEPTH = 128, 4                                     # 128 numbers per square, 4 times (frame, global)


# ---------------------------------------------------------------- the toy rooms
def cameras(n):
    """Random places on a circle around the room. Every camera looks at the middle."""
    a = torch.rand(n, VIEWS) * 2 * np.pi
    up = torch.deg2rad(35 + 15 * torch.rand(n, VIEWS))
    r = 2.6 + .6 * torch.rand(n, VIEWS)
    place = torch.stack([r * up.cos() * a.cos(), r * up.cos() * a.sin(), r * up.sin()], -1)
    front = nn.functional.normalize(.25 * (torch.rand(n, VIEWS, 3) - .5) - place, dim=-1)
    right = nn.functional.normalize(torch.linalg.cross(front, torch.tensor([0., 0, 1]).expand_as(front)), dim=-1)
    return place, torch.stack([right, torch.linalg.cross(front, right), front], -2)      # right, down, front


def rooms(n):
    """n toy rooms: the pictures, and the true pointmaps in the room of camera 1."""
    place, turn = cameras(n)
    v, u = torch.meshgrid((torch.arange(H) + .5 - H / 2) / 38, (torch.arange(W) + .5 - W / 2) / 38, indexing="ij")
    ray = torch.stack([u, v, torch.ones_like(u)], -1).reshape(-1, 3) @ turn              # n, views, pixels, 3
    start = place[:, :, None]

    dist = -start[..., 2] / ray[..., 2]                                                  # every ray meets the floor
    spot = start + dist[..., None] * ray
    tiles = torch.rand(n, 6, 6, 3)
    ij = ((spot[..., :2] + 1.5) * 2).floor().long()
    inside = ((ij >= 0) & (ij < 6)).all(-1)
    ij = ij.clamp(0, 5)
    colour = tiles[torch.arange(n)[:, None, None], ij[..., 0], ij[..., 1]] * inside[..., None] + .25 * ~inside[..., None]

    light = nn.functional.normalize(torch.randn(n, 1, 1, 3) + torch.tensor([0, 0, 1.5]), dim=-1)
    for _ in range(3):                                                                   # three boxes
        yaw = torch.rand(n) * np.pi
        R = torch.stack([torch.stack([yaw.cos(), yaw.sin()], -1), torch.stack([-yaw.sin(), yaw.cos()], -1)], -2)
        middle = 1.4 * (torch.rand(n, 1, 1, 2) - .5)
        half = torch.cat([.12 + .2 * torch.rand(n, 1, 1, 2), .1 + .3 * torch.rand(n, 1, 1, 1)], -1)
        o = torch.cat([(start[..., :2] - middle) @ R.transpose(1, 2)[:, None], start[..., 2:] - half[..., 2:]], -1)
        d = torch.cat([ray[..., :2] @ R.transpose(1, 2)[:, None], ray[..., 2:]], -1)
        near, far = (-half * d.sign() - o) / d, (half * d.sign() - o) / d
        t, side = near.max(-1)
        hit = (t < far.min(-1).values) & (t > 0) & (t < dist)
        normal = nn.functional.one_hot(side, 3) * -d.sign()
        back = torch.cat([normal[..., :2] @ R[:, None], normal[..., 2:]], -1)
        shade = .45 + .55 * (back * light).sum(-1, keepdim=True).clamp(0)
        colour = torch.where(hit[..., None], torch.rand(n, 1, 1, 3) * shade, colour)
        dist = torch.where(hit, t, dist)
    points = start + dist[..., None] * ray
    points = (points - place[:, :1, None]) @ turn[:, :1].transpose(2, 3)                 # as camera 1 sees them
    return colour.reshape(n, VIEWS, H, W, 3), points.reshape(n, VIEWS, H, W, 3)


# ---------------------------------------------------------------- the network
class Block(nn.Module):
    """One normal transformer layer. It knows nothing about photos."""

    def __init__(self):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.look = nn.MultiheadAttention(DIM, 4, batch_first=True)
        self.think = nn.Sequential(nn.Linear(DIM, 2 * DIM), nn.GELU(), nn.Linear(2 * DIM, DIM))

    def forward(self, x):
        y = self.n1(x)
        x = x + self.look(y, y, y, need_weights=False)[0]
        return x + self.think(self.n2(x))


class MiniVGGT(nn.Module):
    def __init__(self):
        super().__init__()
        self.cut = nn.Linear(PATCH * PATCH * 3, DIM)                          # a square becomes 128 numbers
        self.where = nn.Parameter(.02 * torch.randn(1, 1, H * W // PATCH ** 2, DIM))
        self.first = nn.Parameter(.02 * torch.randn(1, 2, 1, DIM))            # "you are photo 1" or "you are not"
        self.frame_layers = nn.ModuleList(Block() for _ in range(DEPTH))
        self.global_layers = nn.ModuleList(Block() for _ in range(DEPTH))
        self.head = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, PATCH * PATCH * 3))

    def forward(self, pictures):
        photos = pictures.shape[1]
        x = self.cut(squares(pictures - .5)) + self.where
        x = x + torch.cat([self.first[:, :1], self.first[:, 1:].expand(-1, photos - 1, -1, -1)], 1)
        x = self.alternate(x)
        return whole(self.head(x)) + torch.tensor([0, 0, 2.9])                # start in the middle of the room

    def alternate(self, x):
        """Every photo alone, then all photos of a room together, and again."""
        rooms, photos, count, numbers = x.shape
        for frame_layer, global_layer in zip(self.frame_layers, self.global_layers):
            x = frame_layer(x.reshape(rooms * photos, count, numbers))
            x = global_layer(x.reshape(rooms, photos * count, numbers))
            x = x.reshape(rooms, photos, count, numbers)
        return x


class MiniAlone(MiniVGGT):
    """The same network, but the photos can not talk to each other."""

    def alternate(self, x):
        rooms, photos, count, numbers = x.shape
        x = x.reshape(rooms * photos, count, numbers)
        for frame_layer, global_layer in zip(self.frame_layers, self.global_layers):
            x = global_layer(frame_layer(x))
        return x.reshape(rooms, photos, count, numbers)


def squares(p):
    """rooms, photos, 24, 32, 3 -> rooms, photos, 48 squares, 48 numbers"""
    return p.unflatten(3, (-1, PATCH)).unflatten(2, (-1, PATCH)).transpose(3, 4).flatten(2, 3).flatten(3)


def whole(s):
    """The way back: squares become a picture again."""
    s = s.unflatten(3, (PATCH, PATCH, 3)).unflatten(2, (H // PATCH, W // PATCH))
    return s.transpose(3, 4).flatten(4, 5).flatten(2, 3)


def error(net, count=512):
    """The mean distance between answer and truth, for photo 1, 2 and 3."""
    torch.manual_seed(1)
    net.eval()
    with torch.inference_mode():
        pictures, truth = rooms(count)
        return (net(pictures) - truth).norm(dim=-1).mean((0, 2, 3)).numpy()


if __name__ == "__main__":
    talk = "alone" not in sys.argv
    steps = 6000
    torch.manual_seed(0)
    net = MiniVGGT() if talk else MiniAlone()
    print("parameters: %.2f million, global attention: %s" % (sum(p.numel() for p in net.parameters()) / 1e6, talk))
    tune = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(tune, 1e-3, total_steps=steps, pct_start=.05)
    start = time.time()
    for step in range(steps):
        net.train()
        pictures, truth = rooms(32)
        loss = (net(pictures) - truth).norm(dim=-1).mean()
        tune.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        tune.step()
        plan.step()
        if step % 500 == 0 or step == steps - 1:
            print("step %5d   loss %.3f   %4.0f s" % (step, loss.item(), time.time() - start), flush=True)
    torch.save(net.state_dict(), "mini_talk.pt" if talk else "mini_alone.pt")
    print("mean error of photo 1, 2, 3 (the room is about 3 units wide):", error(net).round(3))
