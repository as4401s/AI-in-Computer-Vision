"""The photos of cell nuclei (BBBC039, public domain): download, targets for the training, and counting.

What it needs:   numpy, opencv-python
What to expect:  imported by the other scripts; the first run fetches 80 MB
"""
import pathlib
import urllib.request
import zipfile

import cv2
import numpy as np

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)          # these TIFF files have extra tags
DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "bbbc039"
URL = "https://data.broadinstitute.org/bbbc/BBBC039/"


def fetch():
    """Fetches the photos, the masks and the three lists, only once."""
    for name in ("images", "masks", "metadata"):
        if not (DATA / name).is_dir():
            DATA.mkdir(parents=True, exist_ok=True)
            print("fetching", name)
            urllib.request.urlretrieve(URL + name + ".zip", DATA / "x.zip")
            zipfile.ZipFile(DATA / "x.zip").extractall(DATA)
            (DATA / "x.zip").unlink()


def load(part):
    """part: training, validation or test. Gives photos from 0 to 1, and maps with a number for every nucleus."""
    fetch()
    photos, things = [], []
    for name in (DATA / "metadata" / f"{part}.txt").read_text().split():
        a = cv2.imread(str(DATA / "images" / name.replace(".png", ".tif")), cv2.IMREAD_UNCHANGED).astype(np.float32)
        m = cv2.imread(str(DATA / "masks" / name), cv2.IMREAD_UNCHANGED)[..., 2]      # colours: neighbours differ
        ids = np.zeros(m.shape, np.int32)
        for colour in np.unique(m)[1:]:
            n, c = cv2.connectedComponents((m == colour).astype(np.uint8), connectivity=4)
            ids[c > 0] = c[c > 0] + ids.max()
        low, high = np.percentile(a, [1, 99.7])
        photos.append(np.clip((a - low) / (high - low), 0, 1)[:512, :688])            # sides that can be halved 4 times
        things.append(ids[:512, :688])
    return np.array(photos, np.float32), np.array(things)


def gaps(ids, size=3):
    """The thin line between two nuclei that touch: every place with two different nuclei nearby."""
    k = np.ones((size, size), np.uint8)
    f = ids.astype(np.float32)
    big = cv2.dilate(f, k)
    small = -cv2.dilate(np.where(ids > 0, -f, -1e9).astype(np.float32), k)
    return (big > 0) & (small < 1e8) & (big != small)


def count(mask, small=30):
    """Connected areas of a yes/no map, without tiny specks: how many things does it show?"""
    n, ids, info, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    keep = [i for i in range(1, n) if info[i, cv2.CC_STAT_AREA] >= small]
    out = np.zeros(mask.shape, np.int32)
    for j, i in enumerate(keep, 1):
        out[ids == i] = j
    return out
