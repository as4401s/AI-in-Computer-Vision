"""A small network looks for pneumonia, and we write an honest report about it.

What it does : 1. trains a small CNN on PneumoniaMNIST (chest X-rays of children, 28 x 28 pixels)
               2. confusion matrix, precision, recall, F1, ROC and AUC on the test set, for three thresholds
               3. calibration before and after temperature scaling. The temperature is chosen on the validation set
What it needs: numpy, torch. Downloads 4 MB in the first run. About two minutes without a graphics card
Run          : python code/xray_report.py
Not for medical use. This is an example on tiny pictures.
"""
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

from metrics import auc, calibration, confusion, roc, scores

DATA = Path(__file__).resolve().parent.parent / "data"
URL = "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1"


def load():
    """Training, validation and test photos with their labels: 0 is healthy, 1 is pneumonia."""
    file = DATA / "pneumoniamnist.npz"
    if not file.exists():
        file.write_bytes(urllib.request.urlopen(URL).read())
    z = np.load(file)
    return [(z[s + "_images"], z[s + "_labels"].ravel().astype(np.int64)) for s in ("train", "val", "test")]


def prepare(x):
    """Numbers around zero, with one channel."""
    return (torch.from_numpy(np.asarray(x)).float()[:, None] / 255 - 0.57) / 0.17


def network():
    """Three convolutions and one linear layer, like in video 10."""
    layers, wide = [], 1
    for out in (32, 64, 128):
        layers += [nn.Conv2d(wide, out, 3, padding=1, bias=False), nn.BatchNorm2d(out), nn.ReLU(), nn.MaxPool2d(2)]
        wide = out
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(128 * 9, 2))


def train(x, y, epochs=12, seed=0, change=None):
    """Adam, small batches. change: a function that changes every batch a little (augmentation)."""
    torch.manual_seed(seed)
    model, x, y = network(), prepare(x), torch.from_numpy(y)
    step = torch.optim.Adam(model.parameters(), 1e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(x)).split(64):
            loss = nn.functional.cross_entropy(model(change(x[i]) if change else x[i]), y[i])
            step.zero_grad()
            loss.backward()
            step.step()
    return model.eval()


@torch.no_grad()
def logits(model, x):
    """The two raw scores for every photo."""
    return torch.cat([model(p) for p in prepare(x).split(256)])


def temperature(z, y):
    """The one number that makes the shares honest: divide all scores by T, and take the T with the smallest loss."""
    tries = torch.linspace(0.5, 10, 951)
    return float(tries[torch.stack([nn.functional.cross_entropy(z / t, torch.from_numpy(y)) for t in tries]).argmin()])


if __name__ == "__main__":
    (x, y), (xv, yv), (xt, yt) = load()
    print(f"training {len(x):,} photos: {np.bincount(y)}   validation {len(xv)}: {np.bincount(yv)}   test {len(xt)}: {np.bincount(yt)}")
    print(f"a model that always says pneumonia is right for {100 * yt.mean():.1f} % of the test")
    model = train(x, y)
    zv, zt = logits(model, xv), logits(model, xt)
    pv, pt = zv.softmax(1)[:, 1].numpy(), zt.softmax(1)[:, 1].numpy()
    print(f"validation: right for {100 * ((pv > 0.5) == yv).mean():.1f} %   test: right for {100 * ((pt > 0.5) == yt).mean():.1f} %")
    for threshold in (0.5, 0.9, 0.99):
        table = confusion(yt, (pt > threshold).astype(int))
        s = scores(table)
        print(f"threshold {threshold:4.2f}: {table.tolist()}  " + "  ".join(f"{k} {100 * v:.1f} %" for k, v in s.items()))
    print(f"AUC of the test {auc(*roc(yt, pt)):.3f}")
    t = temperature(zv, yv)
    for name, z in (("as it is", zt), (f"divided by T = {t:.2f}", zt / t)):
        share, answer = z.softmax(1).max(1)
        error, rows = calibration(share.numpy(), answer.numpy() == yt)
        print(f"{name}: mean confidence {100 * share.mean():.1f} %, right {100 * (answer.numpy() == yt).mean():.1f} %, calibration error {100 * error:.1f} %")
        for c, r, n in rows:
            print(f"    {n:3d} answers with a confidence around {100 * c:3.0f} %: right {100 * r:3.0f} %")
    np.savez(DATA / "xray_answers.npz", val=zv.numpy(), test=zt.numpy(), yv=yv, yt=yt)
    torch.save(model.state_dict(), DATA / "xray_small.pt")
