"""Are the test photos different from the training photos? We ask a small network to be a detective.

What it does : it sees a photo and has to say from which pile it comes. If the piles are alike, it can only guess (AUC of one half).
               To be fair, we compare only healthy lungs with healthy lungs, and ill ones with ill ones
What it needs: numpy, torch. About two minutes without a graphics card
Run          : python code/detective.py
"""
import numpy as np

from metrics import auc, roc
from xray_report import load, logits, train

if __name__ == "__main__":
    (x, y), (xv, yv), (xt, yt) = load()
    for name, (z, w) in {"training or validation?": (xv, yv), "training or test?": (xt, yt)}.items():
        for kind, text in ((0, "healthy"), (1, "pneumonia")):
            chance = np.random.RandomState(0)
            a, b = x[y == kind], z[w == kind]
            n = len(b)
            photos = np.concatenate([a[chance.permutation(len(a))[:n]], b])
            pile = np.repeat([0, 1], n)
            order, points = chance.permutation(2 * n), np.zeros(2 * n)
            for part in range(4):                               # four rounds: every photo is judged once by a network that never saw it
                test = order[part::4]
                learn = np.setdiff1d(order, test)
                s = logits(train(photos[learn], pile[learn], epochs=8, seed=part), photos[test])
                points[test] = (s[:, 1] - s[:, 0]).numpy()
            print(f"{name:24s} {text:10s} AUC {auc(*roc(pile, points)):.2f}", flush=True)
