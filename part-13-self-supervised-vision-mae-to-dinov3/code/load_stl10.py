"""Loads STL-10: 20,000 photos without any names, and two small sets with names for the test.

What it does : the first run streams the archive (2.6 GB) from the page of the authors, and keeps only the part that we need (about 900 MB)
What it needs: numpy
Data         : STL-10 by Adam Coates, Honglak Lee and Andrew Y. Ng, 2011. The photos come from ImageNet. They are not part of this repository
"""
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data" / "stl10"
URL = "https://cs.stanford.edu/~acoates/stl10/stl10_binary.tar.gz"
ONE = 3 * 96 * 96                                                              # numbers in one photo
KEEP = 20_000                                                                  # so many photos without names


def download():
    """Read the archive like a stream, so that the large file never has to be stored."""
    DATA.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=urllib.request.urlopen(URL), mode="r|gz") as archive:
        for item in archive:
            name = Path(item.name).name
            if not name.endswith(".bin"):
                continue
            size = min(item.size, KEEP * ONE) if name.startswith("unlabeled") else item.size
            source, left = archive.extractfile(item), size
            with open(DATA / name, "wb") as target:
                while left:
                    piece = source.read(min(left, 1 << 20))
                    target.write(piece)
                    left -= len(piece)
            print("saved", name)
            if name.startswith("unlabeled"):
                return                                                         # everything we need is here


def photos(name):
    """Photos as a table (number, 3 colours, 96 rows, 96 columns). The file stores every photo column by column."""
    if not (DATA / "unlabeled_X.bin").exists():
        download()
    x = np.fromfile(DATA / f"{name}_X.bin", np.uint8)
    return x[:len(x) // ONE * ONE].reshape(-1, 3, 96, 96).transpose(0, 1, 3, 2).copy()


def names(name):
    """The name of every photo as a number from 0 to 9. We only use them for the test at the end."""
    return np.fromfile(DATA / f"{name}_y.bin", np.uint8).astype(np.int64) - 1


NAMES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]
