"""Loads MNIST, 70,000 handwritten digits, as simple numpy arrays. The other scripts use it.

The first run downloads about 12 megabytes into the data folder with torchvision.
"""
from pathlib import Path

import numpy as np
from torchvision.datasets import MNIST

DATA = Path(__file__).resolve().parent.parent / "data"


def load(train):
    """60,000 pictures to learn from, or 10,000 pictures for the test. Every picture is a row of 784 numbers from 0 to 1."""
    d = MNIST(DATA, train=train, download=True)
    return d.data.numpy().reshape(-1, 784).astype(np.float32) / 255, d.targets.numpy()
