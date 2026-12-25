"""One click on the tip of the heart, and the same place in other children.

What it does : the same search as match.py, but on real chest X-rays. It compares layer 8 with the last layer. Here, both find nearly the same places
What it needs: torch, timm, numpy, opencv-python. Downloads PneumoniaMNIST with 224 x 224 pixels (204 MB)
Data         : J. Yang and others, MedMNIST v2, licence CC BY 4.0; X-rays by D. Kermany and others, 2018
Run          : python code/match_xray.py
Writes       : data/xray.jpg. This is an experiment for learning, not a medical product
"""
import urllib.request

import cv2
import numpy as np

from dense import DATA, dense, load
from match import find, token_at

PAGE = "https://zenodo.org/records/10519652/files/pneumoniamnist_224.npz?download=1"
CLICK, FIRST, OTHERS = (0.77, 0.74), 20, [3, 25, 27, 46, 54]


if __name__ == "__main__":
    file = DATA / "pneumoniamnist_224.npz"
    if not file.exists():
        urllib.request.urlretrieve(PAGE, file)
    rays = [cv2.cvtColor(np.load(file)["test_images"][i], cv2.COLOR_GRAY2BGR) for i in [FIRST] + OTHERS]
    model, rows = load(), []
    for layer in (7, 11):
        maps = [dense(model, r, (layer,)) for r in rays]
        places = [find(token_at(maps[0], *CLICK), m) for m in maps]
        print(f"layer {layer + 1:2d}:", "  ".join(f"({x:.2f}, {y:.2f})" for x, y, _, _ in places[1:]))
        row = [cv2.resize(r, (448, 448), interpolation=cv2.INTER_CUBIC) for r in rays]
        for picture, (x, y, _, _) in zip(row, places):
            cv2.circle(picture, (int(448 * x), int(448 * y)), 11, (90, 220, 90), -1)
        rows.append(np.hstack(row))
    cv2.imwrite(str(DATA / "xray.jpg"), np.vstack(rows))
    print("written: data/xray.jpg (first row layer 8, second row the last layer)")
