"""Medical example: a trained Vision Transformer reads tissue under the microscope, and we test it in an honest way and in a careless way.

What it does : 1. turns 5,000 small photos (150 x 150 pixels, 8 kinds of tissue) into tokens with DINOv2 (4 registers). The network does not change
               2. trains one small layer on top. Honest test: every slide is the test slide once, and never part of its own training.
                  Careless test: photos of the same slide are in the training and in the test
               3. slides over a large picture (5,000 x 5,000 pixels) of a slide that was not used, and paints a map
What it needs: torch, timm, numpy, opencv-python. Downloads 258 MB of photos (Zenodo) and the network (346 MB) in the first run.
               Without a graphics card, about half an hour. This is not a medical product
Run          : python code/tissue.py
"""
import re
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
from torch import nn

DATA = Path(__file__).resolve().parent.parent / "data"
URL = "https://zenodo.org/api/records/53169/files/Kather_texture_2016_image_tiles_5000.zip/content"
KINDS = ["tumour", "muscle and connective tissue", "mixed tissue", "immune cells", "dead cells and mucus", "healthy glands", "fat", "empty"]
COLOURS = [(60, 60, 230), (200, 160, 90), (170, 130, 200), (220, 90, 40), (90, 170, 220), (90, 190, 80), (60, 220, 240), (235, 235, 235)]    # blue, green, red
SLIDE = 5                                                       # the large picture comes from this slide


def tokens(model, photos):
    """Class token and mean of all patch tokens: 1,536 numbers for one photo."""
    x = np.stack([cv2.resize(p, (154, 154), interpolation=cv2.INTER_CUBIC)[:, :, ::-1] for p in photos]) / 255.0
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    with torch.no_grad():
        z = model.forward_features(torch.from_numpy(x.transpose(0, 3, 1, 2)).float())
    return torch.cat([z[:, 0], z[:, 5:].mean(dim=1)], dim=1).numpy()


def load(model):
    """Tokens, kind and slide number of all 5,000 photos. The slide number is part of every file name."""
    file = DATA / "tissue_tokens.npz"
    if not file.exists():
        folder = DATA / "tissue"
        if not folder.exists():
            urllib.request.urlretrieve(URL, DATA / "tissue.zip")
            zipfile.ZipFile(DATA / "tissue.zip").extractall(folder)
        files = sorted(folder.rglob("*.tif"))
        x = np.concatenate([tokens(model, [cv2.imread(str(f)) for f in files[i:i + 50]]) for i in range(0, len(files), 50)])
        np.savez(file, x=x, y=[int(f.parent.name[:2]) - 1 for f in files], slide=[int(re.search(r"HE-(\d+)", f.name)[1]) for f in files])
    d = np.load(file)
    return d["x"], d["y"], d["slide"]


def learn(x, y):
    """One layer: 1,536 numbers in, 8 scores out."""
    torch.manual_seed(0)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    x = nn.functional.normalize(x, dim=1)
    mean, spread = x.mean(dim=0), x.std(dim=0) + 1e-6
    layer = nn.Linear(x.shape[1], 8)
    step = torch.optim.AdamW(layer.parameters(), 1e-3, weight_decay=0.1)
    for _ in range(60):
        for i in torch.randperm(len(x)).split(128):
            step.zero_grad()
            nn.functional.cross_entropy(layer((x[i] - mean) / spread), y[i]).backward()
            step.step()
    return lambda z: layer((nn.functional.normalize(torch.from_numpy(z), dim=1) - mean) / spread).detach().softmax(dim=1).numpy()


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = timm.create_model("vit_base_patch14_reg4_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=154).eval()
    x, y, slide = load(model)

    # Honest: one slide after the other is the test
    good = np.zeros(len(y), bool)
    for s in range(1, 11):
        test = slide == s
        good[test] = learn(x[~test], y[~test])(x[test]).argmax(axis=1) == y[test]
        print(f"slide {s:2d} is new: right for {100 * good[test].mean():.0f} % of {test.sum():,} photos")
    print(f"honest test, all ten slides: {100 * good.mean():.1f} % of {len(y):,} photos")
    for k in range(8):
        print(f"  {KINDS[k]:29s} {100 * good[y == k].mean():.0f} %")

    # Careless: mix all photos, and take one fifth for the test
    order = np.random.RandomState(0).permutation(len(y))
    test, train = order[:1000], order[1000:]
    print(f"careless test, photos of the same slides in both parts: {100 * (learn(x[train], y[train])(x[test]).argmax(axis=1) == y[test]).mean():.1f} %")

    # The large picture: a window of 150 x 150 pixels, 100 pixels further every time
    large = cv2.imread(str(DATA / "tissue_large.jpg"))
    seats = range(0, large.shape[0] - 149, 100)
    ask = learn(x[slide != SLIDE], y[slide != SLIDE])
    p = np.concatenate([ask(tokens(model, [large[r:r + 150, c:c + 150] for c in seats])) for r in seats]).reshape(len(seats), len(seats), 8)
    np.save(DATA / "tissue_map.npy", p.astype(np.float32))
    kinds = p.argmax(axis=2)
    print(f"large picture: {len(seats)} x {len(seats)} places,", ", ".join(f"{KINDS[k]} {100 * (kinds == k).mean():.0f} %" for k in np.argsort(-np.bincount(kinds.flatten(), minlength=8)) if (kinds == k).any()))
    colour = np.array(COLOURS, np.uint8)[kinds]
    colour = cv2.resize(colour, (1500, 1500), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(DATA / "tissue_colours.jpg"), cv2.addWeighted(cv2.resize(large, (1500, 1500), interpolation=cv2.INTER_AREA), 0.5, colour, 0.5, 0))
    print("saved data/tissue_colours.jpg")
