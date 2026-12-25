"""A convolution with two loops, checked against PyTorch, and what happens if the picture moves.

What it does : slides a 3 x 3 filter over a real photo, compares every number with torch, and moves the photo by 40 pixels
What it needs: numpy, opencv-python, torch
Run          : python code/conv_by_hand.py
"""
from pathlib import Path

import cv2
import numpy as np
import torch

DATA = Path(__file__).resolve().parent.parent / "data"


def convolution(x, w):
    """x is a grey picture, w is the filter."""
    k = len(w)
    out = np.zeros((x.shape[0] - k + 1, x.shape[1] - k + 1))
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (x[i: i + k, j: j + k] * w).sum()
    return out


if __name__ == "__main__":
    photo = cv2.imread(str(DATA / "dog_and_cat.jpg"), cv2.IMREAD_GRAYSCALE)[:, 320:]
    x = photo.astype(np.float64) / 255
    w = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float64)
    ours = convolution(x, w)
    theirs = torch.nn.functional.conv2d(torch.from_numpy(x)[None, None], torch.from_numpy(w)[None, None])[0, 0].numpy()
    print("photo", x.shape, "-> feature map", ours.shape)
    print("largest difference to PyTorch:", f"{abs(ours - theirs).max():.12f}")

    moved = np.zeros_like(x)
    moved[:, 40:] = x[:, :-40]
    again = convolution(moved, w)
    print("photo moved by 40 pixels, feature map moved by 40 pixels, largest difference:", f"{abs(again[:, 41:] - ours[:, 1:-40]).max():.12f}")
    cv2.imwrite(str(DATA / "feature_map.png"), np.clip(np.abs(ours) * 128, 0, 255).astype(np.uint8))
    print("saved data/feature_map.png")
