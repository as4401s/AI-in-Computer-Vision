"""Grad-CAM: where did the network look when it said "cat"?

What it does : takes the last feature maps of ResNet-18, asks how much each of them counts for one answer,
               adds them up, and lays the result over the photo as a heat map
What it needs: numpy, torch, torchvision, opencv-python. Downloads ResNet-18 (45 MB) in the first run
What to expect: the same photo, two questions, two different places
Run          : python code/grad_cam.py
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import ResNet18_Weights, resnet18

DATA = Path(__file__).resolve().parent.parent / "data"
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
NAMES = WEIGHTS.meta["categories"]


def prepare(photo):
    """A photo from OpenCV as ResNet-18 wants it: red first, colour first, and its usual number range."""
    x = photo[:, :, ::-1] / 255.0
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.from_numpy(x.transpose(2, 0, 1).copy()).float()[None]


def grad_cam(model, x, answer):
    """Five steps: keep the maps, go backwards from one score, take the mean slope, add up, keep the positive part."""
    kept = []
    hook = model.layer4.register_forward_hook(lambda layer, inp, out: kept.append(out))
    score = model(x)[0, answer]
    hook.remove()
    maps = kept[0]
    slope = torch.autograd.grad(score, maps)[0]
    weight = slope.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weight * maps).sum(dim=1))[0]
    return (cam / (cam.max() + 1e-9)).detach().numpy()


def heat(photo, cam, size=448):
    """The heat map in colours, half transparent, on top of the photo."""
    photo = photo if photo.ndim == 3 else cv2.cvtColor(photo, cv2.COLOR_GRAY2BGR)
    k = size / photo.shape[0]
    photo = cv2.resize(photo, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    big = cv2.resize(cam, (photo.shape[1], photo.shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    colour = cv2.applyColorMap((big * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(photo, 0.5, colour, 0.5, 0)


if __name__ == "__main__":
    model = resnet18(weights=WEIGHTS).eval()
    photo = cv2.imread(str(DATA / "dog_and_cat.jpg"))
    x = prepare(photo)
    print("photo", tuple(x.shape))
    for name in ("golden retriever", "Egyptian cat"):
        cam = grad_cam(model, x, NAMES.index(name))
        left, right = cam[:, :cam.shape[1] // 2].sum(), cam[:, cam.shape[1] // 2:].sum()
        print(f"{name:17s} map {cam.shape}, {100 * left / (left + right):.0f} % of the heat on the left photo, "
              f"{100 * right / (left + right):.0f} % on the right photo")
        cv2.imwrite(str(DATA / f"grad_cam_{name.split()[-1]}.jpg"), heat(photo, cam))
    print("saved data/grad_cam_retriever.jpg and data/grad_cam_cat.jpg")
