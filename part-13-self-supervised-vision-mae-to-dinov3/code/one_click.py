"""The view of a drone: click on one thing, and find everything that looks like it. No names, no training.

What it does : slides over a large photo from the air, collects the patch tokens of DINOv2, and compares them with the patch that you click on
What it needs: torch, timm, numpy, opencv-python. Downloads one network (85 MB)
Run          : python code/one_click.py          or with your own photo and place: python code/one_click.py photo.jpg 0.72 0.08
"""
import sys

import cv2
import numpy as np
import timm
import torch
from torch.nn import functional as F

from gram import DATA, patch_tokens

SIDE = 74                                                                      # one window has 74 x 74 patches of 14 x 14 pixels
STEP = 44                                                                      # the windows overlap, so that no border is visible


def starts(total):
    """Where the windows begin, so that they cover everything."""
    n = max(1, int(np.ceil((total - SIDE) / STEP)) + 1)
    return [round(i * (total - SIDE) / max(1, n - 1)) for i in range(n)]


if __name__ == "__main__":
    file = sys.argv[1] if len(sys.argv) > 1 else DATA / "from_the_air.jpg"
    photo = cv2.imread(str(file))
    rows, cols = photo.shape[0] * 2 // 14, photo.shape[1] * 2 // 14             # the photo is made two times larger
    large = cv2.resize(photo, (cols * 14, rows * 14), interpolation=cv2.INTER_CUBIC)
    model = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=14 * SIDE).eval()
    soft = torch.hann_window(SIDE + 2, periodic=False)[1:-1]
    soft = (soft[:, None] * soft)[:, :, None]                                   # the middle of a window counts more than its border
    tokens, weight = torch.zeros(rows, cols, 384), torch.zeros(rows, cols, 1)
    windows = [(r, c) for r in starts(rows) for c in starts(cols)]
    for r, c in windows:
        cut = large[r * 14:(r + SIDE) * 14, c * 14:(c + SIDE) * 14]
        tokens[r:r + SIDE, c:c + SIDE] += soft * patch_tokens(model, cut, 14 * SIDE).view(SIDE, SIDE, -1)
        weight[r:r + SIDE, c:c + SIDE] += soft
    tokens = tokens / weight
    tokens = F.normalize(tokens - tokens.mean(dim=(0, 1)), dim=-1)              # take away what all patches have in common
    print(f"{len(windows)} windows, {rows} x {cols} patches")
    clicks = {"tree": (0.72, 0.28), "grass": (0.83, 0.45), "road": (0.135, 0.42)} if len(sys.argv) < 4 else {"click": (float(sys.argv[2]), float(sys.argv[3]))}
    for name, (x, y) in clicks.items():
        r, c = int(y * rows), int(x * cols)
        like = (tokens @ F.normalize(tokens[r - 1:r + 2, c - 1:c + 2].mean(dim=(0, 1)), dim=0)).numpy()
        np.save(DATA / f"like_{name}.npy", like.astype(np.float32))
        mask = cv2.resize(like, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_LINEAR) > 0.4
        out = photo.copy()
        out[mask] = out[mask] // 2 + np.array([31, 105, 127], np.uint8)
        cv2.imwrite(str(DATA / f"click_{name}.jpg"), out)
        print(f"{name:6s} click at {x:.2f}, {y:.2f}: {100 * mask.mean():.0f} % of the picture is similar")
