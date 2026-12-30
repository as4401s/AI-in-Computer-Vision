"""pictures.py : two open sets of pictures, 128 x 128 pixels, and a short sentence for every picture.

  butterflies   963 butterflies of the Smithsonian Institution (CC0). The sentence comes from the colours that we measured: "a black and blue butterfly"
  blood cells   2,400 cells of eight kinds, from BloodMNIST (CC BY 4.0). The sentence says the kind: "a blood cell, eosinophil"

What it needs:   torch, numpy, pillow, data/pictures.tar.gz (in this folder)
"""
import json
import tarfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"
KINDS = ["basophil", "eosinophil", "erythroblast", "immature granulocyte", "lymphocyte", "monocyte", "neutrophil", "platelet"]


def load():
    """All pictures (numbers from 0 to 255) and all sentences."""
    folder = DATA / "pictures"
    if not folder.exists():
        with tarfile.open(DATA / "pictures.tar.gz") as t:
            t.extractall(folder, filter="data")
    text = json.loads((folder / "butterfly.json").read_text())
    files = [(folder / "butterfly" / f"{k}.jpg", v) for k, v in sorted(text.items())]
    files += [(p, f"a blood cell, {KINDS[int(p.name[0])]}") for p in sorted((folder / "blood").glob("*.jpg"))]
    x = np.stack([np.asarray(Image.open(p)) for p, _ in files])
    return torch.from_numpy(x).permute(0, 3, 1, 2), [s for _, s in files]


def to_net(x):
    """0 .. 255 becomes -1 .. 1"""
    return x.float() / 127.5 - 1


def sheet(x, columns, name):
    """Saves many pictures as one large picture."""
    x = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().cpu()
    n, c, h, w = x.shape
    rows = n // columns
    x = x[:rows * columns].reshape(rows, columns, c, h, w).permute(0, 3, 1, 4, 2).reshape(rows * h, columns * w, c).numpy()
    (DATA / "out").mkdir(parents=True, exist_ok=True)
    Image.fromarray(x).save(DATA / "out" / name, quality=95)


if __name__ == "__main__":
    x, text = load()
    print(tuple(x.shape), text[0], "|", text[-1])
    sheet(to_net(x[torch.linspace(0, len(x) - 1, 40).long()]), 10, "pictures.jpg")
