"""The formulas of Video 1 in code: every line that you see on the screen, with its output.

What it does : slides a filter over a picture, turns scores into percentages, measures how wrong an
               answer is, walks downhill with one parameter, mixes three tokens with attention,
               and compares two boxes
What it needs: NumPy
What to expect: the printed numbers are the numbers on the screen in the video
Run          : python code/formulas_in_code.py
"""
import numpy as np


def title(text):
    """Print a heading, so the output is easy to follow."""
    print(f"\n{text}\n" + "-" * len(text))


# ---------------------------------------------------------------- 1. convolution
title("1. Convolution:  S(y, x) = sum of K times I")


def convolve(image, kernel):
    """Slide the filter over the picture, multiply, and add up."""
    k = len(kernel)                                            # 3
    h, w = image.shape
    out = np.zeros((h - k + 1, w - k + 1))                     # the size of the result
    for y in range(out.shape[0]):                              # down
        for x in range(out.shape[1]):                          # and to the right
            window = image[y:y+k, x:x+k]
            out[y, x] = (window * kernel).sum()                # multiply, then add up
    return out


image = np.array([[0, 0, 0, 9, 9]] * 5)                        # dark on the left, bright on the right
kernel = np.array([[-1, 0, 1]] * 3)
print(convolve(image, kernel))


def new_size(width, filter_size, padding=0, step=1):
    """How wide is the picture after a convolution?"""
    return (width + 2 * padding - filter_size) // step + 1


print("5 pixels, no padding :", new_size(5, 3))
print("32 pixels, padding 1 :", new_size(32, 3, padding=1))

# ---------------------------------------------------------------- 2. softmax
title("2. Softmax:  p = e^z / sum of all e^z")
z = np.array([2.0, 1.0, 0.1])
p = np.exp(z) / np.exp(z).sum()
print(p.round(2))                                              # 66 %, 24 %, 10 %

# ---------------------------------------------------------------- 3. the loss
title("3. The loss:  L = -ln(p of the right answer)")
for chance in (0.99, 0.66, 0.10):
    print(f"right answer got {chance:.0%}: loss {-np.log(chance):.2f}")

# ---------------------------------------------------------------- 4. learning, one step at a time
title("4. Gradient descent:  w = w - rate * slope")
x, target = 2.0, 6.0                                           # one example: from 2 we want to get 6
w, rate = 1.0, 0.1                                             # the parameter starts at a random place
for step in range(4):
    error = w * x - target                                     # how far off are we?
    loss = error ** 2
    slope = 2 * error * x                                      # how does the loss change with w?
    print(f"w = {w:.2f}  loss = {loss:5.2f}")
    w = w - rate * slope                                       # one step downhill

w, rate = 1.0, 0.3                                             # the same walk with steps that are too large
print("with a learning rate of 0.3:")
for step in range(4):
    error = w * x - target
    print(f"w = {w:.2f}  loss = {error ** 2:.1f}")
    w = w - rate * 2 * error * x

# ---------------------------------------------------------------- 5. attention
title("5. Attention:  softmax(Q K^T / sqrt(d)) V")


def softmax(scores):
    """The same function as in part 2."""
    e = np.exp(scores)
    return e / e.sum(-1, keepdims=True)


q = np.array([2.0, 0.0, 0.0, 2.0])                             # the question of one token
K = np.array([[1, 0, 0, 1], [1, 0, 1, 0], [0, 1, 0, 0]])       # what the three tokens offer
V = np.array([10.0, 20.0, 30.0])                               # what they have to say
scores = K @ q / np.sqrt(len(q))                               # compare, and divide by the root of d
weights = softmax(scores)
print("scores :", scores)
print("weights:", weights.round(2))
print("result :", (weights @ V).round(1))

# ---------------------------------------------------------------- 6. how good is a box
title("6. Intersection over union")


def iou(a, b):
    """Boxes are left, top, right, bottom."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    shared = max(0, w) * max(0, h)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return shared / (area(a) + area(b) - shared)


print("iou(a, b) =", iou((0, 0, 6, 4), (2, 0, 8, 4)))              # the two boxes of the video
print("far apart =", iou((0, 0, 2, 2), (5, 5, 7, 7)))              # these two do not touch
