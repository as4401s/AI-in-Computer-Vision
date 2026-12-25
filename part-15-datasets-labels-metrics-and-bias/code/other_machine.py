"""Another clinic, another machine: the same X-rays, only brighter, darker, softer or with more noise.

What it does : trains the small CNN once without and once with augmentation, and tests both on changed copies of the test photos
What it needs: numpy, torch, opencv-python. About five minutes without a graphics card
Run          : python code/other_machine.py
"""
import cv2
import numpy as np
import torch

from xray_report import load, logits, train

CHANGE = {"the same machine": lambda p, c: p,
          "brighter": lambda p, c: 255 * (p / 255) ** 0.6,
          "darker": lambda p, c: 255 * (p / 255) ** 1.6,
          "less contrast": lambda p, c: (p - 128) * 0.6 + 128,
          "more noise": lambda p, c: p + c.normal(0, 14, p.shape),
          "less sharp": lambda p, c: cv2.GaussianBlur(p, (0, 0), 1.0)}


def machine(x, name):
    """All photos as if they came from another machine."""
    chance = np.random.RandomState(0)
    return np.clip([CHANGE[name](p.astype(np.float32), chance) for p in x], 0, 255).astype(np.uint8)


def augment(x):
    """Every photo gets a new brightness, a new contrast, a little noise, and moves by up to two pixels."""
    n = len(x)
    light = (x * 0.17 + 0.57).clamp(1e-3, 1) ** torch.empty(n, 1, 1, 1).uniform_(-0.6, 0.6).exp()
    x = (light - 0.57) / 0.17 * torch.empty(n, 1, 1, 1).uniform_(0.6, 1.2) + torch.empty(n, 1, 1, 1).uniform_(-0.4, 0.4)
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1).uniform_(0, 0.35)
    r, c = torch.randint(-2, 3, (2,)).tolist()
    return torch.roll(x, (r, c), (2, 3))


if __name__ == "__main__":
    (x, y), (xv, yv), (xt, yt) = load()
    plain, trained = train(x, y, seed=0), train(x, y, seed=0, change=augment)
    print(f"{'':18s} without augmentation   with augmentation")
    for name in CHANGE:
        a, b = [100 * (logits(m, machine(xv, name)).argmax(1).numpy() == yv).mean() for m in (plain, trained)]
        print(f"{name:18s} {a:12.1f} % {b:20.1f} %", flush=True)
