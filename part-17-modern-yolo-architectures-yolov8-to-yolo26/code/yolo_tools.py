"""Small helpers for the other scripts: load a YOLO model, prepare a photo, and read both heads.

What it needs:   ultralytics (tested with version 8.4.254), torch, torchvision, opencv-python
What to expect:  run alone, it prints how one photo goes into the network and what comes out
"""
import json
from pathlib import Path
from urllib.request import urlretrieve
import cv2
import numpy as np
import torch
from ultralytics import YOLO

DATA = Path(__file__).resolve().parent.parent / "data"
WEB = {"street.jpg": "http://images.cocodataset.org/val2017/000000210273.jpg",
       "luggage.jpg": "http://images.cocodataset.org/val2017/000000475678.jpg",
       "zebras.jpg": "http://images.cocodataset.org/val2017/000000218424.jpg",
       "road.jpg": "http://images.cocodataset.org/val2017/000000227511.jpg"}


def load(name="yolo26n.pt"):
    """A trained YOLO network in test mode. The weights are downloaded once by the package ultralytics."""
    model = YOLO(name).model.eval()
    return model


def photo(name):
    """A photo as height x width x 3 (blue, green, red). The COCO photos are downloaded once."""
    path = Path(name) if Path(name).exists() else DATA / name
    if name in WEB and not path.exists():
        urlretrieve(WEB[name], path)
    return cv2.imread(str(path))


def truth(name):
    """The labels of a COCO photo: a list of (name, box)."""
    return [(o["name"], o["box"]) for o in json.loads((DATA / "truth.json").read_text())[name]["objects"]]


def square(image, size=640):
    """Make the photo fit into a square of 640 x 640 pixels, and fill the rest with grey.

    Returns the picture as a tensor [1, 3, 640, 640], the scale, and the width of the grey bars (left, top)."""
    h, w = image.shape[:2]
    scale = min(size / h, size / w)
    nw, nh = round(w * scale), round(h * scale)
    left, top = round((size - nw) / 2 - .1), round((size - nh) / 2 - .1)
    out = np.full((size, size, 3), 114, np.uint8)
    out[top:top + nh, left:left + nw] = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if scale != 1 else image
    x = torch.from_numpy(out[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255
    return x[None], scale, (left, top)


def places(size=640):
    """The centre of every place, in pixels of the square, and how far apart the places are: [8400, 2] and [8400]."""
    centres, strides = [], []
    for s in (8, 16, 32):                                     # fine, middle and coarse map
        c = (torch.arange(size // s) + .5) * s
        y, x = torch.meshgrid(c, c, indexing="ij")
        centres.append(torch.stack([x.flatten(), y.flatten()], 1))
        strides.append(torch.full((len(c) ** 2,), float(s)))
    return torch.cat(centres), torch.cat(strides)


@torch.no_grad()
def two_heads(model, image):
    """The complete answer of both heads of YOLO26, in pixels of the photo: {"one2many": (boxes, scores), "one2one": ...}.

    boxes is [8400, 4] with left, top, right, bottom. scores is [8400, 80], one probability for every name."""
    x, scale, (left, top) = square(image)
    _, heads = model(x)
    centres, strides = places()
    out = {}
    for name in ("one2many", "one2one"):
        d = heads[name]["boxes"][0].T * strides[:, None]      # four distances: left, top, right, bottom
        box = torch.cat([centres - d[:, :2], centres + d[:, 2:]], 1)
        box = (box - torch.tensor([left, top, left, top])) / scale
        out[name] = box, heads[name]["scores"][0].T.sigmoid()
    return out


if __name__ == "__main__":
    image = photo("street.jpg")
    x, scale, bars = square(image)
    print("photo:", image.shape[1], "x", image.shape[0], "-> network:", list(x.shape), "| grey bars (left, top):", bars)
    c, s = places()
    print("places:", {int(k): int((s == k).sum()) for k in s.unique()}, "together", len(s))
    for name, (box, score) in two_heads(load(), image).items():
        print(f"{name}: boxes {list(box.shape)}, scores {list(score.shape)}, places with a score above 0.25: {int((score.amax(1) > .25).sum())}")
