"""waves.py : why NeRF needs waves. A small network learns one photo, with and without positional encoding.

What it needs:   numpy, opencv-python, torch, and the drone film data/church.mp4 (see data/README.md)
What to expect:  about five minutes. Without the waves, the photo stays blurry. With them, the small windows appear.
                 The pictures are saved in data/out/waves.
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "out" / "waves"
WIDTH, HEIGHT = 320, 180
SHOW = [0, 5, 10, 20, 40, 80, 150, 250, 400, 600, 900, 1300, 2000]        # save a picture after so many steps


def waves(p, count=8):
    """Positional encoding: every number becomes slow and fast waves, like the hands of a clock."""
    turns = [2.0 ** k * np.pi * p for k in range(count)]
    return torch.cat([p] + [t.sin() for t in turns] + [t.cos() for t in turns], 1)


def learn(name, places, colours, steps=2000):
    """A place in the photo goes in, the colour of this pixel comes out."""
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(places.shape[1], 192), nn.ReLU(), nn.Linear(192, 192), nn.ReLU(),
                        nn.Linear(192, 192), nn.ReLU(), nn.Linear(192, 3), nn.Sigmoid())
    tune = torch.optim.Adam(net.parameters(), 1e-3)
    begin, quality = time.time(), []
    for step in range(steps + 1):
        if step in SHOW:
            with torch.no_grad():
                picture = net(places)
            quality.append((step, float(-10 * torch.log10(((picture - colours) ** 2).mean()))))
            picture = picture.reshape(HEIGHT, WIDTH, 3).numpy()[..., ::-1] * 255
            cv2.imwrite(str(OUT / f"w_{name}_{len(quality) - 1:02d}.jpg"), picture.clip(0, 255).astype(np.uint8), [1, 95])
        pick = torch.randint(0, len(places), (8192,))
        loss = ((net(places[pick]) - colours[pick]) ** 2).mean()
        tune.zero_grad()
        loss.backward()
        tune.step()
    print("%-6s %4d steps, %3.0f s, PSNR %.1f" % (name, steps, time.time() - begin, quality[-1][1]), flush=True)
    return quality


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    video = cv2.VideoCapture(str(DATA / "church.mp4"))
    video.set(cv2.CAP_PROP_POS_FRAMES, 600)
    photo = cv2.resize(video.read()[1], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(OUT / "w_true.jpg"), photo, [1, 96])
    colours = torch.tensor(photo[..., ::-1] / 255.).float().reshape(-1, 3)
    y, x = torch.meshgrid(torch.linspace(-1, 1, HEIGHT), torch.linspace(-1, 1, WIDTH), indexing="ij")
    places = torch.stack([x, y], -1).reshape(-1, 2)
    result = dict(plain=learn("plain", places, colours), waves=learn("waves", waves(places), colours))
    json.dump(result, open(OUT / "waves.json", "w"))
