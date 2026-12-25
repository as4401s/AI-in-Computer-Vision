"""Is the plant ill? A linear probe and an attentive probe on frozen patch tokens.

What it does : 1. DINO turns every photo of a bean leaf into 256 patch tokens. The large network stays frozen, nothing in it is trained
               2. linear probe: the average of all tokens, and one small layer on top
               3. attentive probe: learns which patches are important, takes a weighted average, and then one small layer
What it needs: torch, timm, numpy, opencv-python. Downloads 1,295 photos (180 MB). About 6 minutes for the tokens, 1 minute for the probes
Data         : beans, Makerere AI Lab, 2020, licence MIT (Hugging Face: AI-Lab-Makerere/beans)
Run          : python code/probe_leaves.py
"""
import io
import urllib.request
import zipfile

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from dense import DATA, crop, dense, load

PAGE = "https://huggingface.co/datasets/AI-Lab-Makerere/beans/resolve/main/data/"
KINDS = ["healthy", "angular_leaf_spot", "bean_rust"]


def photos(split):
    """All photos of one part of the data set, with their names."""
    file = DATA / "beans" / f"{split}.zip"
    file.parent.mkdir(exist_ok=True)
    if not file.exists():
        urllib.request.urlretrieve(PAGE + file.name, file)
    with zipfile.ZipFile(file) as z:
        for name in sorted(z.namelist()):
            if name.endswith(".jpg") and not name.startswith("_"):
                yield cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR), KINDS.index(name.split("/")[-2])


def tokens(split):
    """Patch tokens (photos, 256, 384) and names. Saved after the first run, because the network never changes."""
    file = DATA / f"leaves_{split}.pt"
    if not file.exists():
        model = load(side=16)
        pairs = [(dense(model, crop(p)).flatten(0, 1).half(), k) for p, k in photos(split)]
        torch.save((torch.stack([t for t, _ in pairs]), torch.tensor([k for _, k in pairs])), file)
    x, y = torch.load(file)
    return x.float() * 384 ** 0.5, y                 # length one is very small per number, so scale to about one


class Linear(nn.Module):
    """The average of all patches, then one layer: one score for every kind."""

    def __init__(self, width=384, kinds=3):
        super().__init__()
        self.head = nn.Linear(width, kinds)

    def forward(self, x):
        return self.head(x.mean(1))


class Attentive(nn.Module):
    """One learned question. Every patch gets a weight, all weights add up to one."""

    def __init__(self, width=384, kinds=3):
        super().__init__()
        self.question = nn.Parameter(torch.zeros(width))      # starts with zeros: all patches count the same
        self.head = nn.Linear(width, kinds)

    def weights(self, x):
        """How much does every patch count? Only for the picture of the weights."""
        return (x @ self.question / x.shape[-1] ** 0.5).softmax(-1)

    def forward(self, x):
        s = x @ self.question / x.shape[-1] ** 0.5
        a = s.softmax(-1)
        return self.head((a[..., None] * x).sum(1))


def train(probe, x, y, steps=600, rate=3e-3):
    """Trains only the small probe."""
    best = torch.optim.AdamW(probe.parameters(), rate, weight_decay=0.05)
    for _ in range(steps):
        pick = torch.randint(len(x), (64,))
        loss = F.cross_entropy(probe(x[pick]), y[pick])
        best.zero_grad(), loss.backward(), best.step()
    return probe


@torch.no_grad()
def right(probe, x, y):
    return 100 * (probe(x).argmax(1) == y).float().mean().item()


if __name__ == "__main__":
    (x, y), (xv, yv), (xt, yt) = [tokens(s) for s in ("train", "validation", "test")]
    print(f"{len(x):,} photos for training, {len(xv)} for validation, {len(xt)} for the test; {tuple(x.shape[1:])} per photo")
    for name, make in (("linear probe", Linear), ("attentive probe", Attentive)):
        runs = []
        for seed in range(5):
            torch.manual_seed(seed)
            probe = train(make(), x, y)
            runs.append((right(probe, xv, yv), right(probe, xt, yt)))
        v, t = np.array(runs).T
        print(f"{name:<16} {sum(p.numel() for p in probe.parameters()):5,} numbers to learn   validation {v.mean():.1f} %   test {t.mean():.1f} % (five runs, {t.min():.1f} to {t.max():.1f})")
    w = probe.weights(xt).detach()
    half = w.shape[1] // 2
    print(f"the half of the patches that counts more gets {100 * w.topk(half).values.sum(1).mean():.0f} % of the weight (without learning it would be 50 %)")
    torch.save(dict(weights=w, answers=probe(xt).argmax(1), names=yt), DATA / "leaves_attention.pt")
    few = torch.cat([torch.where(y == k)[0][:10] for k in range(3)])
    torch.manual_seed(0)
    print(f"linear probe with only ten photos per kind: test {right(train(Linear(), x[few], y[few]), xt, yt):.1f} %")
