"""Find out how a block has moved, like the encoder of every video codec does.

What it does : takes two neighbouring frames of a pineapple on a belt, cuts one block out of the new
               frame, and looks for the place in the old frame where it fits best; then it does the
               same for all blocks, copies them, and measures what is still wrong (the residual)
What it needs: numpy and opencv-python
What to expect: the best step is (18, 0), and the mean difference falls from about 7.3 to about 0.6
Run          : python code/motion_search.py          (the search in pure Python takes about a minute)
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent


def grey(name):
    """Read a picture and keep only its brightness, as whole numbers that may become negative."""
    return cv2.cvtColor(cv2.imread(str(HERE.parent / "data" / name)), cv2.COLOR_BGR2GRAY).astype(int)


old, new = grey("belt_before.png"), grey("belt_now.png")
SIZE, REACH = 16, 24                       # blocks of 16 x 16 pixels, and we look 24 pixels around


def search(x, y):
    """Try every step (u, v) and return the one with the smallest sum of absolute differences."""
    block = new[y:y + SIZE, x:x + SIZE]
    best = (10 ** 9, 0, 0)
    for v in range(-REACH, REACH + 1):
        for u in range(-REACH, REACH + 1):
            if not (0 <= x + u <= old.shape[1] - SIZE and 0 <= y + v <= old.shape[0] - SIZE):
                continue                   # this place is outside of the old frame
            there = old[y + v:y + v + SIZE, x + u:x + u + SIZE]
            sad = abs(block - there).sum()
            # a very small extra price for long steps keeps plain grey blocks where they are
            price = sad + 2 * (abs(u) + abs(v))
            if price < best[0]:
                best = (price, u, v)
    return best[1], best[2]


# --- 1. One block in the middle of the pineapple --------------------------------------------------
x, y = 28 * SIZE, 20 * SIZE
u, v = search(x, y)
block = new[y:y + SIZE, x:x + SIZE]
print("same place :", abs(block - old[y:y + SIZE, x:x + SIZE]).sum())
print("best place :", abs(block - old[y + v:y + v + SIZE, x + u:x + u + SIZE]).sum())
print("best step  :", (u, v))
a, b = y + 4, x + 4                        # the 4 x 4 pixels that we look at in the lesson
small = new[a:a + 4, b:b + 4]
print("4 x 4 pixels:", abs(small - old[a:a + 4, b:b + 4]).sum(), "at the same place,",
      abs(small - old[a + v:a + v + 4, b + u:b + u + 4]).sum(), "at the best place")

# --- 2. All blocks: copy each one from its best place ------------------------------------------------
rows, cols = new.shape[0] // SIZE, new.shape[1] // SIZE
prediction = old.copy()
for r in range(rows):
    for c in range(cols):
        x, y = c * SIZE, r * SIZE
        u, v = search(x, y)
        prediction[y:y + SIZE, x:x + SIZE] = old[y + v:y + v + SIZE, x + u:x + u + SIZE]

# --- 3. What is still wrong? ---------------------------------------------------------------------------
h = rows * SIZE
difference = abs(new - old)[:h]
residual = abs(new - prediction)[:h]
print(f"mean difference without motion vectors: {difference.mean():.2f}")
print(f"mean difference with motion vectors   : {residual.mean():.2f}")
print(f"clearly different pixels: {100 * (difference > 10).mean():.1f} % before, {100 * (residual > 10).mean():.1f} % after")
