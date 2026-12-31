"""worked_examples.py : every small calculation of video 44, with numpy only.

What it needs:   numpy
How to run it:   python worked_examples.py
What to expect:  the numbers of the video, see the README
"""
import numpy as np


def title(text):
    print(f"\n{text}\n" + "-" * len(text))


title("The race (CLIP): softmax of the scores 2, 1 and 0")
scores = np.array([2.0, 1.0, 0.0])
powers = np.exp(scores)                                        # e to the power of every score
print("e to the power of the scores", powers.round(2), "  sum", powers.sum().round(2))
print("divided by the sum          ", (100 * powers / powers.sum()).round(0), "percent")

title("Yes or no (SigLIP): the sigmoid")
sigmoid = lambda x: 1 / (1 + np.exp(-x))
for s in (0, 2, -4):
    print(f"score {s:2d} -> {100 * sigmoid(s):.0f} percent")

title("The pairwise sigmoid loss of two pictures and two sentences")
scores = np.array([[2.0, -1.0], [0.0, 3.0]])                   # row: picture, column: sentence
labels = 2 * np.eye(2) - 1                                     # +1 for a right pair, -1 for a wrong pair
numbers = scores * labels
losses = np.log(1 + np.exp(-numbers))
print("score x label", (numbers + 0.0).ravel())
print("loss per pair", losses.ravel().round(2), "  sum", losses.sum().round(2), "  divided by 2 pictures", (losses.sum() / 2).round(2))

title("At the beginning, SigLIP says no: score = 10 x dot product - 10")
print(f"dot product 0 -> {100 * sigmoid(10 * 0 - 10):.3f} percent yes")
print("1,000 pictures and 1,000 sentences:", 1000 * 1000, "pairs,", 1000, "of them are right")

title("Pause and try: a right pair with the score -1")
print("loss", np.log(1 + np.exp(1)).round(2), "  (1 + e =", (1 + np.exp(1)).round(2), ")")

title("Patches and tokens")
print("960 x 544 pixels in patches of 16 x 16:", 960 // 16, "x", 544 // 16, "=", 960 // 16 * (544 // 16), "patches")
print("2 x 2 patches become one token:        ", 960 // 32, "x", 544 // 32, "=", 960 // 32 * (544 // 32), "tokens")
print("32 x 32 patches, packed 4 x 4:         ", 32 // 4, "x", 32 // 4, "=", (32 // 4) ** 2, "tokens")
print("AnyRes, four tiles and an overview:     5 x 24 x 24 =", 5 * 24 * 24, "tokens")
print("640 x 960 pixels, native resolution:   ", 640 // 32, "x", 960 // 32, "=", 640 // 32 * (960 // 32), "tokens")

title("Pixel shuffle: four lists become one long list, nothing is lost")
tokens = np.arange(4 * 4 * 3).reshape(4, 4, 3)                 # 4 x 4 patches with 3 numbers each
packed = tokens.reshape(2, 2, 2, 2, 3).transpose(0, 2, 1, 3, 4).reshape(4, 12)
print("before", tokens.shape, " after", packed.shape, "  same numbers:", sorted(tokens.ravel()) == sorted(packed.ravel()))

title("From 0..1000 to pixels")
for x, y, w, h in ((444, 556, 960, 540), (250, 500, 800, 600)):
    print(f"point {x}, {y} in a picture of {w} x {h}: pixel {x / 1000 * w:.0f}, {y / 1000 * h:.0f}")

title("Three numbers for every token (multimodal RoPE): time, row, column")
place = {(t, r, c): [t, r, c] for t in range(1, 3) for r in range(1, 5) for c in range(1, 7)}
for name, key in (("this token", (1, 3, 5)), ("its neighbour on the right", (1, 3, 6)), ("the one below", (1, 4, 5)), ("the same place, one picture later", (2, 3, 5))):
    print(f"{name:34s}{place[key]}")
