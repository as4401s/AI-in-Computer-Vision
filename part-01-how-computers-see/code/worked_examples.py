"""Every number that is worked out by hand in Video 1, How Computers See.

What it does : repeats the small calculations of the video, one after the other
What it needs: NumPy and Pillow (Pillow only opens the cat photo)
What to expect: the printed numbers are the numbers on the screen in the video
Run          : python code/worked_examples.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PHOTO = HERE.parent / "data" / "cat.png"


def title(text):
    """Print a heading, so the output is easy to follow."""
    print(f"\n{text}\n" + "-" * len(text))


# ---------------------------------------------------------------- 1. a picture is a block of numbers
title("1. A picture is a block of numbers")
photo = np.asarray(Image.open(PHOTO).convert("RGB"))      # rows, columns, colours
tensor = photo.transpose(2, 0, 1)                          # the order used in the course: channels, height, width
print("shape of the cat photo (channels, height, width):", tensor.shape)
print("how many numbers:", tensor.size)                    # 3 x 300 x 451
print("one pixel of the fur (red, green, blue):", photo[60, 200].tolist())

grey = np.asarray(Image.open(PHOTO).convert("L"))          # one number per pixel: 0 is black, 255 is white
print("the edge of the eye, 8 by 8 pixels:")
print(grey[104:112, 168:176])

print("small picture, 10 wide, 5 high:", 3 * 5 * 10, "numbers")
print("phone photo, 12 million pixels:", 3 * 12_000_000, "numbers")

# ---------------------------------------------------------------- 2. one convolution
title("2. One convolution, step by step")
patch = np.array([[0, 0, 0, 9, 9]] * 5)                    # dark on the left, bright on the right
kernel = np.array([[-1, 0, 1]] * 3)                        # the filter: minus one, zero, plus one
result = np.zeros((3, 3), int)
for row in range(3):                                       # slide the filter down ...
    for col in range(3):                                   # ... and to the right
        window = patch[row:row + 3, col:col + 3]
        result[row, col] = (window * kernel).sum()         # multiply each pair, then add up
print("the tiny picture:\n", patch, "\nthe filter:\n", kernel, "\nthe feature map:\n", result, sep="")

# ---------------------------------------------------------------- 3. counting parameters
title("3. Counting the parameters of the small network")
one_filter = 3 * 3 * 3 + 1                                 # 3 x 3 pixels in 3 colours, plus one bias
block_one = 16 * one_filter
block_two = 32 * (16 * 3 * 3 + 1)                          # each filter looks at all 16 pictures of block one
head = 10 * (32 * 8 * 8 + 1)                               # each output looks at 2,048 numbers
print("one filter of block one:", one_filter)
print("block one:", block_one)
print("block two:", block_two)
print("head     :", head)
print("together :", block_one + block_two + head)

# ---------------------------------------------------------------- 4. softmax
title("4. From scores to percentages (softmax)")
scores = np.array([2.0, 1.0, 0.1])
positive = np.exp(scores)                                  # every score becomes positive, large ones grow faster
percent = positive / positive.sum() * 100                  # divide by the total
print("scores  :", scores)
print("positive:", positive.round(1), " total:", positive.sum().round(1))
print("percent :", percent.round().astype(int))

# ---------------------------------------------------------------- 5. how good is a box
title("5. Intersection over union (IoU)")


def iou(a, b):
    """IoU of two boxes. A box is (left, top, right, bottom)."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    shared = width * height
    together = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared
    return shared, together, shared / together


shared, together, value = iou((0, 0, 6, 4), (2, 0, 8, 4))
print(f"two boxes of 24 squares: shared {shared}, together {together}, IoU {value}")
shared, together, value = iou((0, 0, 5, 2), (0, 1, 5, 3))
print(f"two boxes of 10 squares: shared {shared}, together {together}, IoU {value:.2f}")

# ---------------------------------------------------------------- 6. from a score to a decision
title("6. From a score to a decision")
THRESHOLD = 0.80
for name, score in (("corgi photo", 0.917), ("old cars", 0.573)):
    print(f"{name}: {score:.1%} ->", "accept" if score >= THRESHOLD else "ask a person")
