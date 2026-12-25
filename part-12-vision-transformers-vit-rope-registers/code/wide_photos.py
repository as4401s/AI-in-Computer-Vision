"""Why a learned list of positions breaks on wide photos, and rotary positions do not.

What it does : two trained networks of the size Small look at photos of ImageNette, square (224 x 224) and wide (160 x 320 pixels).
               1. learned list, read as one long row   2. the same list, stretched like a picture   3. RoPE in two directions
What it needs: torch, timm, torchvision, numpy, opencv-python. Downloads two networks (88 MB each) and ImageNette (326 MB) in the first run
Run          : python code/wide_photos.py            (100 photos for every name; python code/wide_photos.py 20 is faster)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from timm.layers import resample_abs_pos_embed
from torchvision.datasets import Imagenette

DATA = Path(__file__).resolve().parent.parent / "data"
LEARNED, ROPE = "deit3_small_patch16_224.fb_in1k", "vit_small_patch16_rope_224.naver_in1k"
NUMBERS = [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]          # the ten names of ImageNette in the list of ImageNet


def photo(file, high, wide):
    """Make the photo small enough, and cut the middle out. The mean and the spread are those of ImageNet."""
    a = cv2.imread(str(file))
    k = max(high / a.shape[0], wide / a.shape[1])
    a = cv2.resize(a, (max(wide, round(a.shape[1] * k)), max(high, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    top, left = (a.shape[0] - high) // 2, (a.shape[1] - wide) // 2
    a = (a[top:top + high, left:left + wide, ::-1] / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return a.transpose(2, 0, 1).astype(np.float32)


def network(name, high, wide, how):
    """Load a trained network, and make its position list fit to the new size."""
    model = timm.create_model(name, img_size=(high, wide)).eval()
    weights = timm.create_model(name, pretrained=True).state_dict()
    rows, cols = high // 16, wide // 16
    if how == "one long row":                                       # when the list ends, it starts again
        weights["pos_embed"] = weights["pos_embed"][:, [i % 196 for i in range(rows * cols)]]
    if how == "stretched":
        weights["pos_embed"] = resample_abs_pos_embed(weights["pos_embed"], [rows, cols], [14, 14], num_prefix_tokens=0)
    model.load_state_dict(weights, strict=False)
    return model


def right(model, files, high, wide):
    good = 0
    with torch.no_grad():
        for i in range(0, len(files), 20):
            x = torch.from_numpy(np.stack([photo(f, high, wide) for f, _ in files[i:i + 20]]))
            good += sum(a == NUMBERS[b] for a, (_, b) in zip(model(x).argmax(dim=1).tolist(), files[i:i + 20]))
    return 100 * good / len(files)


if __name__ == "__main__":
    each = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    have = (DATA / "imagenette2-320").exists()
    names = {}
    for file, label in Imagenette(DATA, split="val", size="320px", download=not have)._samples:
        names.setdefault(label, []).append((file, label))
    files = [f for label in sorted(names) for f in sorted(names[label])[:each]]
    for high, wide in ((224, 224), (160, 320)):
        print(f"{len(files):,} photos with {high} x {wide} pixels: {high // 16} rows, {wide // 16} columns")
        for name, how in ((LEARNED, "one long row"), (LEARNED, "stretched"), (ROPE, "RoPE")):
            print(f"  {'learned list, ' + how if name == LEARNED else how:28s} right for {right(network(name, high, wide, how), files, high, wide):.1f} %", flush=True)
