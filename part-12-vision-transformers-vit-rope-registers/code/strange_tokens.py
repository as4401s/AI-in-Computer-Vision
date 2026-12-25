"""Which tokens are much longer than all the others? The same network (DINOv2, size Base), once without and once with four registers.

What it does : sends a photo through both networks, and measures the length of every patch token after every block
What it needs: torch, timm, opencv-python. Downloads two networks (346 MB each) in the first run
Run          : python code/strange_tokens.py            (or with your own photo: python code/strange_tokens.py my_photo.jpg)
"""
import sys
from pathlib import Path

import cv2
import timm
import torch

DATA = Path(__file__).resolve().parent.parent / "data"
NETWORKS = {"without registers": "vit_base_patch14_dinov2.lvd142m", "with four registers": "vit_base_patch14_reg4_dinov2.lvd142m"}


def prepare(file, size=518):
    """A square out of the middle, 518 x 518 pixels: 37 x 37 patches of 14 x 14."""
    a = cv2.imread(str(file))
    h, w = a.shape[:2]
    q = min(h, w)
    a = cv2.resize(a[(h - q) // 2:(h + q) // 2, (w - q) // 2:(w + q) // 2], (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1]
    x = (a / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).float()[None]


def lengths(model, x):
    """The length (norm) of all patch tokens after every block: 12 rows, one column for every patch."""
    seen = []
    hooks = [b.register_forward_hook(lambda m, i, o: seen.append(o[0, model.num_prefix_tokens:].norm(dim=-1))) for b in model.blocks]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return torch.stack(seen)


if __name__ == "__main__":
    files = sys.argv[1:] or [DATA / "corgi.jpg", DATA / "street.jpg"]
    for text, name in NETWORKS.items():
        model = timm.create_model(name, pretrained=True, num_classes=0).eval()
        print(f"{text}: {sum(p.numel() for p in model.parameters()):,} weights, {model.num_prefix_tokens} extra tokens")
        for file in files:
            n = lengths(model, prepare(file))
            times = n.amax(dim=1) / n.median(dim=1).values
            print(f"  {Path(file).name:11s} longest token against a normal one, block 1 to 12:", " ".join(f"{t:.1f}" for t in times))
            print(f"  {'':11s} tokens that are more than five times as long after block 9: {(n[8] > 5 * n[8].median()).sum()} of {n.shape[1]}")
