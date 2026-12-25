"""Opens a self-supervised Vision Transformer and takes out one token for every patch.

What it does : loads the model, prepares a photo, and returns the patch tokens of one or several layers as a map (rows, columns, numbers)
What it needs: torch, timm, numpy, opencv-python. Downloads the weights in the first run (about 85 MB)
Licence      : the weights of DINOv3 have their own licence from Meta. Whoever uses them accepts it. So read it first:
               https://ai.meta.com/resources/models-and-libraries/dinov3-license
               If you do not want that, change MODEL to "dinov2". That model has the same size and the licence Apache 2.0
Run          : python code/dense.py            or with your own photo: python code/dense.py photo.jpg
"""
import sys
from pathlib import Path

import cv2
import timm
import torch
from torch.nn import functional as F

DATA = Path(__file__).resolve().parent.parent / "data"
MODELS = {"dinov3": "vit_small_patch16_dinov3.lvd1689m",       # DINOv3 License of Meta, see above
          "dinov2": "vit_small_patch14_reg4_dinov2.lvd142m"}   # Apache 2.0, free for everybody
MODEL = "dinov3"          # change this one word to "dinov2" for the other model


def load(name=MODEL, side=37):
    """The network without its last layer. side: so many patches in a row."""
    model = timm.create_model(MODELS[name], pretrained=True, num_classes=0, dynamic_img_size=True).eval()
    model.side = side
    return model


def prepare(photo, model):
    """A photo of OpenCV becomes a square of numbers around zero, exactly as many pixels as the patches need."""
    pixels = model.side * model.patch_embed.patch_size[0]
    x = cv2.resize(photo, (pixels, pixels), interpolation=cv2.INTER_AREA if min(photo.shape[:2]) > pixels else cv2.INTER_CUBIC)
    x = torch.from_numpy(x[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255
    mean, spread = [torch.tensor(v).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
    return (x - mean) / spread


@torch.no_grad()
def layers_of(model, photo, layers):
    """One map of patch tokens for every chosen layer, each (side, side, numbers). Every token gets the length one."""
    n = len(model.blocks)
    maps = model.forward_intermediates(prepare(photo, model), indices=[i % n for i in layers], norm=True, output_fmt="NLC", intermediates_only=True)
    return [F.normalize(m[0], dim=-1).view(model.side, model.side, -1) for m in maps]


def dense(model, photo, layers=(-1,)):
    """The maps of the chosen layers, next to each other: (side, side, numbers). Without a choice, only the last layer."""
    return torch.cat(layers_of(model, photo, layers), dim=-1)


def crop(photo, share=(0.0, 0.0, 1.0, 1.0)):
    """The largest square in the middle of a part of the photo."""
    h, w = photo.shape[:2]
    photo = photo[int(share[1] * h):int(share[3] * h), int(share[0] * w):int(share[2] * w)]
    s = min(photo.shape[:2])
    y, x = (photo.shape[0] - s) // 2, (photo.shape[1] - s) // 2
    return photo[y:y + s, x:x + s]


if __name__ == "__main__":
    model = load()
    photo = crop(cv2.imread(sys.argv[1] if len(sys.argv) > 1 else str(DATA / "dog.jpg")))
    x = prepare(photo, model)
    print("model:", MODELS[MODEL], f"  {sum(p.numel() for p in model.parameters()):,} weights, {len(model.blocks)} blocks")
    print("photo in:", tuple(x.shape))
    with torch.no_grad():
        tokens = model.forward_features(x)
    extra = tokens.shape[1] - model.side ** 2
    print("tokens out:", tuple(tokens.shape), f" = {extra} extra tokens (1 class, {extra - 1} registers) + {model.side} x {model.side} patches")
    print("last layer as a map:", tuple(dense(model, photo).shape))
    print("four layers together:", tuple(dense(model, photo, (2, 5, 8, 11)).shape))
