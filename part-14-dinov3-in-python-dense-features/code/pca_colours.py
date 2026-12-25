"""Turns the patch tokens of several photos into colours: the same part of different animals gets the same colour.

What it does : 1. the first principal component separates animal and background   2. the next PCA, only on the animals, gives red, green and blue
What it needs: torch, timm, numpy, opencv-python
Run          : python code/pca_colours.py
Writes       : data/pca_colours.jpg   (photo, first component, animal, colours) and data/pca.npz
"""
import cv2
import numpy as np
import torch

from dense import DATA, crop, dense, load

CUT = 0.15          # where the animal begins on the first component. Chosen by looking: at zero, the sky comes along
PHOTOS = ["dog", "horse", "zebra", "cow", "sheep", "giraffe", "golden", "cat"]


def pca(x, n=3):
    """The n directions in which the tokens differ most. x: (tokens, numbers)."""
    mean = x.mean(0)
    _, size, directions = torch.linalg.svd(x - mean, full_matrices=False)
    share = size ** 2 / (size ** 2).sum()                     # how much of the differences each direction explains
    return mean, directions[:n], share[:n]


def foreground(maps):
    """The first principal component of all photos together. The animal is the side that is seen less often at the border."""
    x = torch.stack(maps)                                      # (photos, rows, columns, numbers)
    mean, d, share = pca(x.flatten(0, 2), 1)
    score = (x - mean) @ d[0]
    border = torch.cat([score[:, 0].flatten(), score[:, -1].flatten(), score[:, :, 0].flatten(), score[:, :, -1].flatten()])
    if border.mean() > score.mean():
        score = -score
    return score, share[0].item()


def colours(maps, mask):
    """PCA on the animal patches of all photos. The top three components become red, green and blue."""
    # every animal loses its own average first. Then it does not matter any more what kind of animal it is, only the part matters
    x = torch.stack([m - m[k].mean(0) for m, k in zip(maps, mask)])
    mean, d, share = pca(x[mask], 3)
    y = (x - mean) @ d.T
    y = y * y[mask].pow(3).mean(0).sign()                      # plus or minus is free. We choose it so that the smaller group is bright
    low, high = torch.quantile(y[mask], 0.02, dim=0), torch.quantile(y[mask], 0.98, dim=0)
    return ((y - low) / (high - low)).clamp(0, 1) * mask[..., None], share


if __name__ == "__main__":
    model = load()
    photos = [crop(cv2.imread(str(DATA / f"{n}.jpg"))) for n in PHOTOS]
    maps = [dense(model, p) for p in photos]
    score, first = foreground(maps)
    mask = score > CUT
    rgb, share = colours(maps, mask)
    print(f"{len(PHOTOS)} photos, {len(PHOTOS) * model.side ** 2:,} patches, {maps[0].shape[-1]} numbers each")
    print(f"first component explains {100 * first:.0f} % of all differences")
    for n, m in zip(PHOTOS, mask):
        print(f"  {n:<8} animal: {100 * m.float().mean():3.0f} % of the patches")
    print("on the animals, the top three components explain", ", ".join(f"{100 * s:.0f} %" for s in share), f"= {100 * share.sum():.0f} % together")
    big = lambda a: cv2.resize(a, (370, 370), interpolation=cv2.INTER_NEAREST)
    grey = ((score - score.min()) / (score.max() - score.min()) * 255).byte().numpy()
    rows = [[cv2.resize(p, (370, 370), interpolation=cv2.INTER_AREA), cv2.cvtColor(big(g), cv2.COLOR_GRAY2BGR), cv2.cvtColor(big(m.byte().numpy() * 255), cv2.COLOR_GRAY2BGR),
             big((c.numpy()[:, :, ::-1] * 255).astype(np.uint8))] for p, g, m, c in zip(photos, grey, mask, rgb)]
    cv2.imwrite(str(DATA / "pca_colours.jpg"), np.hstack([np.vstack(r) for r in rows]))
    np.savez_compressed(DATA / "pca.npz", score=score.numpy().astype(np.float32), rgb=rgb.numpy().astype(np.float32), share=share.numpy())
    print("written: data/pca_colours.jpg")
