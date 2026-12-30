"""pictures.py : the open data sets. Every picture has 28 x 28 pixels, with values from -1 (black) to 1 (white).

  small    60,000 clothes (Fashion-MNIST, MIT licence) and 60,000 digits (MNIST, CC BY-SA 3.0): labels 0 to 9 are digits, 10 to 19 are clothes
  blood    11,959 blood cells in colour, 8 kinds (BloodMNIST from MedMNIST v2, CC BY 4.0)

What it needs:   torch, numpy, the internet for the first time (75 MB)
"""
import gzip
import urllib.request
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parents[1] / "data"
CLOTHES = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"
DIGITS = "https://ossci-datasets.s3.amazonaws.com/mnist/"
BLOOD = "https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1"
NAMES = [*"0123456789", "T-shirt", "trousers", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"]
CELLS = ["basophil", "eosinophil", "erythroblast", "immature granulocyte", "lymphocyte", "monocyte", "neutrophil", "platelet"]


def get(link, name):
    path = DATA / "sets" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(link, timeout=120).read())
    return path


def idx(link, name, skip):
    """The files of MNIST: a short head, and then only bytes."""
    return np.frombuffer(gzip.decompress(get(link + name, ("f_" if "fashion" in link else "m_") + name).read_bytes()), np.uint8, offset=skip)


def load(what, part="train"):
    """Pictures as N x colours x 28 x 28, and their labels."""
    if what == "blood":
        d = np.load(get(BLOOD, "bloodmnist.npz"))
        x, y = d[part + "_images"].transpose(0, 3, 1, 2), d[part + "_labels"][:, 0]
    else:
        p = "train" if part == "train" else "t10k"
        x = [idx(link, p + "-images-idx3-ubyte.gz", 16).reshape(-1, 1, 28, 28) for link in (DIGITS, CLOTHES)]
        y = [idx(link, p + "-labels-idx1-ubyte.gz", 8).astype(int) + add for link, add in ((DIGITS, 0), (CLOTHES, 10))]
        x, y = np.concatenate(x), np.concatenate(y)
    return torch.tensor(np.array(x), dtype=torch.float32) / 127.5 - 1, torch.tensor(np.array(y), dtype=torch.long)


if __name__ == "__main__":
    for what in ("small", "blood"):
        x, y = load(what)
        print(what, tuple(x.shape), "values from", float(x.min()), "to", float(x.max()), "labels", y.min().item(), "to", y.max().item())
