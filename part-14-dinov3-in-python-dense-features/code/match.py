"""Click on one animal, find the same part on another animal. No training, no names: zero-shot correspondence.

What it does : takes the patch under a click, compares it with every patch of the second photo (cosine similarity), and returns the best place
What it needs: torch, timm, numpy, opencv-python
Run          : python code/match.py
Writes       : data/match.jpg and data/match.npz
"""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from dense import DATA, crop, dense, load

# clicks on the photo of the dog: x and y as a share of the picture
CLICKS = {"ear": (0.505, 0.13), "nose": (0.59, 0.33), "front paw": (0.515, 0.73), "tail": (0.12, 0.62), "back": (0.27, 0.36)}
OTHERS = ["horse", "zebra", "cow", "sheep", "giraffe", "cat"]


def token_at(tokens, x, y):
    """The token of the patch under the click."""
    side = tokens.shape[0]
    return tokens[int(y * side), int(x * side)]


def similarity(token, tokens):
    """Cosine similarity of one token with every patch of a photo: 1 means the same direction."""
    return F.cosine_similarity(token[None, None], tokens, dim=-1)


def find(token, tokens, sharp=20):
    """The best patch, made finer with its eight neighbours. Returns x, y, similarity, and the whole map."""
    s = similarity(token, tokens)
    row, col = divmod(int(s.argmax()), s.shape[1])
    # the best patch and its neighbours. Similar ones count more
    r = torch.arange(max(row - 1, 0), min(row + 2, s.shape[0]))
    c = torch.arange(max(col - 1, 0), min(col + 2, s.shape[1]))
    w = (sharp * s[r][:, c]).flatten().softmax(0)
    w = w.view(len(r), len(c))
    x = (w.sum(0) * (c + 0.5)).sum() / s.shape[1]
    y = (w.sum(1) * (r + 0.5)).sum() / s.shape[0]
    return x.item(), y.item(), s.max().item(), s


if __name__ == "__main__":
    model = load()
    pictures = {n: crop(cv2.imread(str(DATA / f"{n}.jpg"))) for n in ["dog"] + OTHERS}
    maps = {n: dense(model, p) for n, p in pictures.items()}
    draw = {n: cv2.resize(p, (600, 600), interpolation=cv2.INTER_AREA) for n, p in pictures.items()}
    out, colour = {}, [(80, 200, 255), (120, 255, 120), (255, 160, 80), (200, 120, 255), (255, 255, 90)]
    for (part, (x, y)), c in zip(CLICKS.items(), colour):
        cv2.circle(draw["dog"], (int(600 * x), int(600 * y)), 11, c, -1)
        line = []
        for n in OTHERS:
            u, v, s, heat = find(token_at(maps["dog"], x, y), maps[n])
            out[f"{part}/{n}"], out[f"heat/{part}/{n}"] = np.array([u, v, s]), heat.numpy()
            cv2.circle(draw[n], (int(600 * u), int(600 * v)), 11, c, -1)
            line.append(f"{n} ({u:.2f}, {v:.2f}) {s:.2f}")
        print(f"{part:<10}", "  ".join(line))
    cv2.imwrite(str(DATA / "match.jpg"), np.hstack([draw[n] for n in ["dog"] + OTHERS]))
    np.savez_compressed(DATA / "match.npz", **out)
    print("written: data/match.jpg")
