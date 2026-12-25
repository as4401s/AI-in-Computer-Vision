"""Medical example: how many names do we need, if the network has already learned to see without names?

What it does : takes the tokens of 5,000 small photos of tissue (8 kinds, 10 slides), names only a few photos of every kind,
               and compares every new photo with the mean of the named ones. Every slide is the test slide once
What it needs: numpy, and the file tissue_tokens.npz from video 12. Run code/tissue.py of part 12 first
Run          : python code/few_names.py
"""
from pathlib import Path

import numpy as np

FILE = Path(__file__).resolve().parents[2] / "part-12-vision-transformers-vit-rope-registers" / "data" / "tissue_tokens.npz"

if __name__ == "__main__":
    d = np.load(FILE)
    x, y, slide = d["x"], d["y"], d["slide"]
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    chance = np.random.RandomState(0)
    for n in (1, 2, 5, 10, 20):
        results = []
        for _ in range(10):                                    # ten times, because the choice of the named photos is luck
            good = np.zeros(len(y), bool)
            for test in range(1, 11):
                others = np.where(slide != test)[0]            # names only from the other nine slides
                named = [chance.choice(others[y[others] == kind], n, replace=False) for kind in range(8)]
                middle = np.stack([x[i].mean(axis=0) for i in named])
                middle /= np.linalg.norm(middle, axis=1, keepdims=True)
                good[slide == test] = (x[slide == test] @ middle.T).argmax(axis=1) == y[slide == test]
            results.append(100 * good.mean())
        print(f"{n:2d} named photos of every kind ({8 * n:3d} names): right for {np.mean(results):.1f} % of {len(y):,} photos on new slides (+- {np.std(results):.1f})")
    print("all named photos of nine slides, and one small layer: 80.9 % (see tissue.py in part 12)")
