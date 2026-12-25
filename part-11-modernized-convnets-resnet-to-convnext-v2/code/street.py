"""A large street photo: ConvNeXt slides over all of it, and finds every traffic light. A small copy of the photo is not enough.

What it does : turns ConvNeXt-Tiny into one large stamp (as in video 10), and asks "traffic light?" at every place,
               first for a small copy of the photo, and then for the full photo
What it needs: numpy, torch, torchvision, opencv-python. Downloads ConvNeXt-Tiny (114 MB) in the first run
Run          : python code/street.py            (or with your own photo: python code/street.py my_street.jpg)
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

DATA = Path(__file__).resolve().parent.parent / "data"
WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
NAMES = WEIGHTS.meta["categories"]


def prepare(photo):
    """Red first, colour first, and the number range that the network knows."""
    x = (photo[:, :, ::-1] / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).float()[None]


def class_map(model, x):
    """Percent for all 1,000 names at every place of the photo."""
    with torch.no_grad():
        maps = nn.functional.avg_pool2d(model.features(x), 3, stride=1, padding=1)
        norm, _, last = model.classifier
        return last(norm(maps).permute(0, 2, 3, 1)).softmax(dim=-1)[0].numpy()


def spots(p, limit=0.5):
    """How many separate places are above the limit?"""
    return cv2.connectedComponents((p > limit).astype(np.uint8), connectivity=8)[0] - 1


if __name__ == "__main__":
    model = convnext_tiny(weights=WEIGHTS).eval()
    light = NAMES.index("traffic light")
    for file in sys.argv[1:] or (DATA / "street_day.jpg", DATA / "street_night.jpg"):
        file = Path(file)
        photo = cv2.imread(str(file))
        h, w = photo.shape[:2]
        for width in (320, w):
            small = cv2.resize(photo, (width, round(width * h / w)), interpolation=cv2.INTER_AREA)
            p = class_map(model, prepare(small))[:, :, light]
            print(f"{file.name:17s} {width:>5} pixels wide -> map {p.shape[1]:>2} x {p.shape[0]:>2}   "
                  f"traffic light: {spots(p)} spots, the best one {100 * p.max():.0f} %")
            big = cv2.resize(p, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
            colour = cv2.applyColorMap((255 * big).astype(np.uint8), cv2.COLORMAP_JET)
            cv2.imwrite(str(DATA / f"lights_{file.stem.replace('street_', '')}_{width}.jpg"), cv2.addWeighted(photo, 0.6, colour, 0.4, 0))
    print("saved the heat maps in data/")
