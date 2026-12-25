"""Loads CIFAR-10: 60,000 small colour photos (32 x 32 pixels) of ten things.

The first run downloads about 170 MB through torchvision and keeps the numbers in data/cifar10.npz.
"""
from pathlib import Path
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
NAMES = ["plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def load():
    """Returns training pictures, training answers, test pictures and test answers."""
    file = DATA / "cifar10.npz"
    if not file.exists():
        from torchvision.datasets import CIFAR10
        parts = {}
        for name, train in (("train", True), ("test", False)):
            d = CIFAR10(DATA, train=train, download=True)
            parts["x_" + name], parts["y_" + name] = d.data, np.array(d.targets, np.uint8)
        np.savez_compressed(file, **parts)
    z = np.load(file)
    return z["x_train"], z["y_train"], z["x_test"], z["y_test"]


if __name__ == "__main__":
    x, y, xt, yt = load()
    print("training", x.shape, " test", xt.shape, " names", NAMES)
