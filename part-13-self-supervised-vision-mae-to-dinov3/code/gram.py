"""The Gram matrix: which patches of a photo are friends? And the loss of Gram anchoring.

What it does : 1. a tiny example with three patches  2. the real Gram matrix of a photo, from DINOv2, and the friends of one patch
What it needs: torch, timm, numpy, opencv-python. Downloads one network (85 MB)
Run          : python code/gram.py            or with your own photo: python code/gram.py photo.jpg 0.5 0.45
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from torch.nn import functional as F

DATA = Path(__file__).resolve().parent.parent / "data"


def gram(x):
    """Every patch with every patch. x is a table: one row for every patch."""
    x = F.normalize(x, dim=-1)
    return x @ x.transpose(-2, -1)


def gram_loss(student, old):
    """Gram anchoring: the friendships of the student should stay the friendships of the old network."""
    return ((gram(student) - gram(old)) ** 2).sum()


def patch_tokens(model, photo, size):
    """All patch tokens of one photo, made `size` pixels wide and high (a multiple of 14)."""
    x = cv2.resize(photo, (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1] / 255.0
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    with torch.no_grad():
        z = model.forward_features(torch.from_numpy(x.transpose(2, 0, 1)).float()[None])
    return z[0, model.num_prefix_tokens:]


if __name__ == "__main__":
    # 1. Three patches: ear, nose, tree. Similarities as they are in the video
    old = torch.tensor([[1, 0.8, 0.0], [0.8, 1, 0.1], [0.0, 0.1, 1]])
    new = torch.tensor([[1, 0.5, 0.4], [0.5, 1, 0.1], [0.4, 0.1, 1]])
    print("old friendships minus new ones:", (new - old).tolist())
    print(f"squared and added up: {((new - old) ** 2).sum():.2f}")

    # 2. A real photo
    file = sys.argv[1] if len(sys.argv) > 1 else DATA / "corgi.jpg"
    x, y = [float(v) for v in sys.argv[2:4]] if len(sys.argv) > 3 else (0.51, 0.46)     # the patch: 51 % from the left, 46 % from the top
    side = 37
    model = timm.create_model("vit_small_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=14 * side).eval()
    photo = cv2.imread(str(file))
    tokens = patch_tokens(model, photo, 14 * side)
    table = gram(tokens)
    row = table[int(y * side) * side + int(x * side)]
    print(f"{side * side:,} patches, Gram matrix {tuple(table.shape)} with {table.numel():,} similarities")
    print(f"the chosen patch: most similar {row.topk(2).values[1]:.2f}, least similar {row.min():.2f}, half of all patches are below {row.median():.2f}")
    picture = cv2.applyColorMap((row.view(side, side).clamp(0, 1).numpy() * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(str(DATA / "friends.png"), cv2.resize(picture, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_NEAREST))
    print("saved data/friends.png")
    noise = tokens + 0.5 * tokens.std() * torch.randn_like(tokens)
    turn = torch.linalg.qr(torch.randn(tokens.shape[1], tokens.shape[1]))[0]
    print(f"Gram loss after turning all tokens in the same way: {gram_loss(tokens @ turn, tokens):.4f}")
    print(f"Gram loss after adding noise to the tokens        : {gram_loss(noise, tokens):,.0f}")
