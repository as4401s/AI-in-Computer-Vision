"""lift_splat.py : six photos become one map from above. The idea of Lift, Splat, Shoot (Philion and Fidler, 2020), small.

What it needs:   torch, numpy, and the file data/street.npz of this folder (one moment of a street in San Francisco)
What to expect:  every step with its shape, and how many numbers the network learns. A few seconds, no training
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path(__file__).resolve().parents[1] / "data"
DISTANCES = torch.arange(2., 50.)          # 48 distances: 2 m, 3 m, ... 49 m
SIZE, CELL, HALF = 200, .5, 50.            # the map: 200 x 200 cells of half a metre, 50 metres to every side
STEP = 14                                  # one patch of the photo is 14 x 14 pixels


def lift(scores, features):
    """Every patch goes to all distances at once, and the features are as strong as the probability there."""
    alpha = scores.softmax(dim=1)                 # 48 probabilities
    return alpha[:, None] * features[:, :, None]  # the outer product


def splat(lifted, cell, inside):
    """All lifted features fall onto the map. In every cell, we add them up."""
    x = lifted.permute(0, 2, 3, 4, 1)[inside]  # only what is on the map
    grid = torch.zeros(SIZE * SIZE, x.shape[1])
    grid.index_add_(0, cell[inside], x)        # the sum in every cell
    return grid.T.reshape(-1, SIZE, SIZE)


def cells(lens, camera_from_car, h, w, turn=0.):
    """Where does every patch land at every distance? The number of the cell, and whether it is on the map."""
    v, u = torch.meshgrid(torch.arange(h) * STEP + STEP / 2, torch.arange(w) * STEP + STEP / 2, indexing="ij")
    pixel = torch.stack([u, v, torch.ones_like(u)]).float().reshape(3, -1)
    where, inside = [], []
    s, c = np.sin(turn), np.cos(turn)
    for K, E in zip(lens, camera_from_car):
        ray = torch.linalg.inv(K) @ pixel                                          # the direction of every patch
        points = DISTANCES[:, None, None] * ray[None]                              # and the place at every distance
        points = E[:3, :3].T @ (points - E[:3, 3][None, :, None])                  # from the camera to the car
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        x, y = c * x - s * y, s * x + c * y                                        # (training: the whole map turns)
        i, j = ((x + HALF) / CELL).floor().long(), ((y + HALF) / CELL).floor().long()
        ok = (i >= 0) & (i < SIZE) & (j >= 0) & (j < SIZE) & (z > -4) & (z < 6)
        where.append((j * SIZE + i).reshape(-1, h, w)), inside.append(ok.reshape(-1, h, w))
    return torch.stack(where), torch.stack(inside)


def block(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class MapNet(nn.Module):
    """A small convolutional network that reads the map from above and answers for every cell: car? road?"""

    def __init__(self, channels, width=48):
        super().__init__()
        self.a = nn.Sequential(nn.Conv2d(channels, width, 5, 2, 2, bias=False), nn.BatchNorm2d(width), nn.ReLU(True), block(width, width))
        self.b = nn.Sequential(block(width, 2 * width, 2), block(2 * width, 2 * width))
        self.c = nn.Sequential(block(2 * width, 4 * width, 2), block(4 * width, 4 * width), block(4 * width, 2 * width))
        self.d = block(4 * width, width)
        self.e = block(2 * width, width)
        self.f = nn.Sequential(nn.ConvTranspose2d(width, 24, 4, 2, 1), nn.ReLU(True), nn.Conv2d(24, 2, 3, 1, 1))

    def forward(self, x):
        up = nn.functional.interpolate
        a = self.a(x)                                     # 200 x 200 -> 100 x 100
        b = self.b(a)                                     # 50 x 50: every cell sees more of the street
        c = self.c(b)                                     # 25 x 25
        d = self.d(torch.cat([up(c, scale_factor=2.), b], 1))
        e = self.e(torch.cat([up(d, scale_factor=2.), a], 1))
        return self.f(e)                                  # back to 200 x 200, two answers per cell


class CameraMap(nn.Module):
    """Features of the photos -> 48 scores for the distance and 32 new features -> lift -> splat."""

    def __init__(self, channels=96, features=32):
        super().__init__()
        self.head = nn.Sequential(block(channels, 128), nn.Conv2d(128, len(DISTANCES) + features, 1))
        self.features = features

    def forward(self, photos, lens, camera_from_car, turn=0.):
        out = self.head(photos)
        scores, features = out[:, :len(DISTANCES)], out[:, len(DISTANCES):]
        where, inside = cells(lens, camera_from_car, *photos.shape[-2:], turn)
        return splat(lift(scores, features), where, inside), scores


class StreetMap(nn.Module):
    """cameras, laser, or both: the maps are put on top of each other, and one network reads them."""

    def __init__(self, cameras=True, laser=False):
        super().__init__()
        self.cam = CameraMap() if cameras else None
        self.laser = laser
        self.net = MapNet((32 if cameras else 0) + (11 if laser else 0))

    def forward(self, photos, lens, camera_from_car, laser, turn=0.):
        maps, scores = [], None
        if self.cam:
            m, scores = self.cam(photos, lens, camera_from_car, turn)
            maps.append(m)
        if self.laser:
            maps.append(laser)
        return self.net(torch.cat(maps)[None]), scores


def count(net):
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    street = np.load(DATA / "street.npz")
    lens, cam = torch.tensor(street["lens"]), torch.tensor(street["camera_from_car"])
    photos = torch.randn(6, 96, 22, 40)                       # 96 features for every patch of the six photos
    net = StreetMap(cameras=True)
    out = net.cam.head(photos)
    print("features of the photos     ", tuple(photos.shape), "= 6 cameras, 96 numbers, 22 x 40 patches")
    lifted = lift(out[:, :48], out[:, 48:])
    print("lifted                     ", tuple(lifted.shape), "= 32 numbers at 48 distances")
    where, inside = cells(lens, cam, 22, 40)
    print("places in the air          ", f"{where.numel():,}", "of them on the map:", f"{int(inside.sum()):,}")
    grid = splat(lifted, where, inside)
    print("splatted                   ", tuple(grid.shape), "= 32 numbers for every cell of the map")
    print("car? road?                 ", tuple(net.net(grid[None]).shape))
    print("learned numbers: lift", f"{count(net.cam):,}", "+ map", f"{count(net.net):,}", "=", f"{count(net):,}")
