"""mini_nerf.py : a small NeRF, trained from zero on the photos of the village.

What it needs:   numpy, opencv-python, torch, pycolmap; the drone film in data/ and the cameras of COLMAP
                 (run cameras.py first, see the README)
What to expect:  about half an hour of training on a small computer. The pictures are blurry, because the network is
                 small and the training is short. Then it prints the quality and the time for one new picture.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from cameras import DATA, load_cameras

WIDTH, STOPS = 320, 64                                           # pixels of a small photo, questions per ray
SLOW_TO_FAST = 9                                                 # so many waves for every number


def waves(p, count=SLOW_TO_FAST):
    """Positional encoding: slow and fast hands of a clock, for every number."""
    fast = 2.0 ** torch.arange(count) * np.pi
    turns = (p[..., None] * fast).flatten(-2)
    return torch.cat([p, turns.sin(), turns.cos()], -1)


class NeRF(nn.Module):
    """A place goes in, a colour and the thickness of the fog come out. (Without the direction, to keep it small.)"""

    def __init__(self, numbers=160, layers=6):
        super().__init__()
        inside = 3 + 6 * SLOW_TO_FAST
        self.first = nn.ModuleList([nn.Linear(inside, numbers)] + [nn.Linear(numbers, numbers) for _ in range(2)])
        self.second = nn.ModuleList([nn.Linear(numbers + inside, numbers)] + [nn.Linear(numbers, numbers) for _ in range(layers - 4)])
        self.out = nn.Linear(numbers, 4)

    def forward(self, places):
        seen = waves(places)
        x = seen
        for layer in self.first:
            x = torch.relu(layer(x))
        x = torch.cat([x, seen], -1)                             # show the place a second time, as in the paper
        for layer in self.second:
            x = torch.relu(layer(x))
        x = self.out(x)
        return torch.sigmoid(x[..., :3]), nn.functional.softplus(x[..., 3] - 1)


def look(net, start, ray, near, far, shake=True):
    """The colour of every ray: 64 questions, mixed from the front to the back."""
    n = len(ray)
    steps = torch.linspace(0, 1, STOPS + 1)
    if shake:
        steps = steps[:-1] + torch.rand(n, STOPS) / STOPS
    else:
        steps = (steps[:-1] + .5 / STOPS).expand(n, STOPS)
    depth = 1 / (1 / near * (1 - steps) + 1 / far * steps)        # more stops close to the camera
    places = start[:, None] + depth[..., None] * ray[:, None]
    places = places / places.norm(dim=-1, keepdim=True).clamp(min=1) * (2 - 1 / places.norm(dim=-1, keepdim=True).clamp(min=1)) / 2
    colour, fog = net(places)
    length = torch.diff(depth, append=depth[:, -1:] + 1)
    alpha = 1 - torch.exp(-fog * length * 20)
    light = torch.cumprod(torch.cat([torch.ones(n, 1), 1 - alpha + 1e-7], 1), 1)[:, :-1]
    return ((light * alpha)[..., None] * colour).sum(1)


def rays(camera, focal, w, h):
    v, u = torch.meshgrid(torch.arange(h) + .5 - h / 2, torch.arange(w) + .5 - w / 2, indexing="ij")
    ray = torch.stack([u / focal, v / focal, torch.ones_like(u)], -1).reshape(-1, 3) @ camera["turn"].T
    return camera["place"].expand(len(ray), 3), ray


def picture(net, camera, focal, w, h):
    start, ray = rays(camera, focal, w, h)
    with torch.inference_mode():
        parts = [look(net, a, b, .3, 40, shake=False) for a, b in zip(start.split(2048), ray.split(2048))]
    return torch.cat(parts).reshape(h, w, 3)


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    torch.manual_seed(0)
    cameras, focal = load_cameras(WIDTH)
    h = cameras[0]["photo"].shape[0]
    learn = [c for i, c in enumerate(cameras) if i % 8 != 4]      # every 8th photo stays hidden
    hidden = [c for i, c in enumerate(cameras) if i % 8 == 4]
    start = torch.cat([rays(c, focal, WIDTH, h)[0] for c in learn])
    ray = torch.cat([rays(c, focal, WIDTH, h)[1] for c in learn])
    truth = torch.cat([c["photo"].reshape(-1, 3) for c in learn])

    net = NeRF()
    print("%.0f thousand parameters, %d photos to learn from" % (sum(p.numel() for p in net.parameters()) / 1e3, len(learn)))
    tune = torch.optim.Adam(net.parameters(), 2e-3)
    plan = torch.optim.lr_scheduler.ExponentialLR(tune, (1 / 30) ** (1 / steps))
    begin = time.time()
    for step in range(steps + 1):
        pick = torch.randint(0, len(ray), (1024,))
        loss = ((look(net, start[pick], ray[pick], .3, 40) - truth[pick]) ** 2).mean()
        tune.zero_grad()
        loss.backward()
        tune.step()
        plan.step()
        if step % 500 == 0:
            new = picture(net, hidden[len(hidden) // 2], focal, WIDTH, h)
            print("step %5d   %4.0f s   hidden photo: PSNR %.1f" % (step, time.time() - begin, -10 * torch.log10(((new - hidden[len(hidden) // 2]["photo"]) ** 2).mean())), flush=True)
            torch.save(net.state_dict(), DATA / "out" / "nerf.pt")
    quality = [float(-10 * torch.log10(((picture(net, c, focal, WIDTH, h) - c["photo"]) ** 2).mean())) for c in hidden]
    print("all hidden photos: PSNR %.1f" % np.mean(quality))
    begin = time.time()
    big = picture(net, hidden[len(hidden) // 2], focal * 3, WIDTH * 3, h * 3)
    print("one picture with %d x %d pixels: %.0f seconds" % (WIDTH * 3, h * 3, time.time() - begin))
    cv2.imwrite(str(DATA / "out" / "nerf.png"), (big.numpy()[..., ::-1] * 255).clip(0, 255))
