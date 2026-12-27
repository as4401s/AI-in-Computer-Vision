"""How many equal things can DETR find? It has only 100 queries.

What it needs:   torch, transformers, opencv-python
What to expect:  up to about 50 bottles all are found, with 100 bottles about three quarters. The test follows an idea of the DETR paper.
"""
import cv2
import numpy as np
from detr_tools import answers, load_detr, photo


def sheet(bottle, n, seed=0, cols=10, rows=10, cell=(80, 60)):
    """An empty picture with n copies of the bottle, on random places of a grid."""
    picture = np.full((rows * cell[1], cols * cell[0], 3), 235, np.uint8)
    h, w = bottle.shape[:2]
    for k in np.random.default_rng(seed).permutation(cols * rows)[:n]:
        row, col = divmod(int(k), cols)
        y, x = row * cell[1] + (cell[1] - h) // 2, col * cell[0] + (cell[0] - w) // 2
        picture[y:y + h, x:x + w] = bottle
    return picture


if __name__ == "__main__":
    model = load_detr()
    bottle = cv2.resize(photo("bottles.jpg")[98:320, 250:352], (26, 56), interpolation=cv2.INTER_AREA)
    label = model.config.label2id["bottle"]
    for n in (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
        found = []
        for seed in range(3):
            prob, _ = answers(model, sheet(bottle, n, seed))
            score, name = prob[:, :-1].max(-1)
            found.append(int(((score > .7) & (name == label)).sum()))
        print(f"{n:3d} bottles: found {found}, on average {np.mean(found):.0f}", flush=True)
