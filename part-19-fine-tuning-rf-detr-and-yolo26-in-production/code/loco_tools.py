"""Small helpers for the other scripts: the labels of the LOCO dataset, the photos, and boxes.

LOCO (Logistics Objects in Context) has 5,097 labelled photos of five real warehouses, and it is in the public domain (CC0).
The photos are in one zip file of 769 MB. We don't need all of it: these helpers read only the photos that are asked for.

What it needs:   numpy, opencv-python (and the internet in the first run)
What to expect:  run alone, it prints how many photos and boxes the dataset has
"""
import collections
import io
import json
import os
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen, urlretrieve
import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
LABELS = "https://raw.githubusercontent.com/tum-fml/loco/main/rgb/loco-all-v1.json"      # 104 MB
PHOTOS = "https://go.mytum.de/239870"                                                    # 769 MB
NAMES = ["pallet", "small load carrier", "stillage", "pallet truck", "forklift"]
NUMBER = {7: 0, 3: 1, 10: 2, 11: 3, 5: 4}                                                # LOCO number -> our number


class FarFile(io.RawIOBase):
    """A file on a server that is read piece by piece. So zipfile can take single photos out of a big zip file."""

    def __init__(self, url):
        with urlopen(Request(url, method="HEAD")) as answer:
            self.url, self.size, self.at = answer.url, int(answer.headers["Content-Length"]), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, step, start=0):
        self.at = step + (0, self.at, self.size)[start]
        return self.at

    def readinto(self, room):
        n = min(len(room), self.size - self.at)
        if n <= 0:
            return 0
        with urlopen(Request(self.url, headers={"Range": f"bytes={self.at}-{self.at + n - 1}"})) as answer:
            piece = answer.read()
        room[:len(piece)] = piece
        self.at += len(piece)
        return len(piece)


def labels():
    """All labelled photos as a list of dictionaries: id, path, size, warehouse, names [n] and boxes [n, 4] (left, top, right, bottom)."""
    file = Path(os.environ.get("LOCO_LABELS", DATA / "loco-all-v1.json"))
    if not file.exists():
        print("downloading the labels (104 MB) ...")
        urlretrieve(LABELS, file)
    raw, boxes = json.loads(file.read_text()), collections.defaultdict(list)
    for a in raw["annotations"]:
        x, y, w, h = map(float, a["bbox"])
        boxes[a["image_id"]].append([NUMBER[a["category_id"]], x, y, x + w, y + h])
    out = []
    for i in raw["images"]:
        b = np.array(boxes[i["id"]], np.float32).reshape(-1, 5)
        path = i["path"].lstrip("/")
        out.append(dict(id=i["id"], path=path, size=(i["width"], i["height"]), warehouse=int(path.split("subset-")[1][0]),
                        names=b[:, 0].astype(int), boxes=b[:, 1:]))
    return out


def open_photos():
    """The zip file with all photos. If you have downloaded it, put its place into the variable LOCO_ZIP."""
    here = os.environ.get("LOCO_ZIP")
    return zipfile.ZipFile(here if here else io.BufferedReader(FarFile(PHOTOS), 1 << 18))


def picture(raw):
    """The bytes of a jpg file -> height x width x 3 (blue, green, red)."""
    return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)


def iou(a, b):
    """Overlap of every box in a with every box in b."""
    w = (np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).clip(0)
    both = w[..., 0] * w[..., 1]
    area = lambda q: (q[:, 2] - q[:, 0]) * (q[:, 3] - q[:, 1])
    return both / (area(a)[:, None] + area(b)[None] - both + 1e-9)


if __name__ == "__main__":
    photos = labels()
    print(f"{len(photos):,} photos from {len({p['warehouse'] for p in photos})} warehouses, {sum(len(p['names']) for p in photos):,} boxes")
    for n, name in enumerate(NAMES):
        print(f"   {name:19s} {sum(int((p['names'] == n).sum()) for p in photos):7,} boxes in {sum(bool((p['names'] == n).any()) for p in photos):5,} photos")
