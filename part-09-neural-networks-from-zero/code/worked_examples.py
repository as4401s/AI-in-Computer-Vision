"""Every small number that video 9 calculates by hand.

What it does : a neuron, ReLU, softmax, the loss, a walk downhill, backpropagation on two weights, Adam, and counting weights
What it needs: numpy
What to expect: the same numbers as in the video. The full output is in the README
Run          : python code/worked_examples.py
"""
import numpy as np

# --- 1. One neuron: multiply, add up, add the bias, and let only positive numbers through ---------------------------------------
x, w, b = np.array([0.5, 1.0, 0.2]), np.array([2.0, -1.0, 5.0]), -0.5
score = x @ w + b
print("neuron:", x * w, "+ bias", b, "=", round(float(score), 2), "  after ReLU:", max(0.0, round(float(score), 2)))
print("ReLU of -3, 0, 2:", np.maximum(0, np.array([-3, 0, 2])))

# --- 2. How many weights? --------------------------------------------------------------------------------------------------------
layer1, layer2 = 784 * 128 + 128, 128 * 10 + 10
print(f"784 x 128 + 128 = {layer1:,}   128 x 10 + 10 = {layer2:,}   together {layer1 + layer2:,}")

# --- 3. Softmax: scores become parts of one hundred percent ----------------------------------------------------------------------
s = np.array([2.0, 1.0, 0.0])
p = np.exp(s) / np.exp(s).sum()
print("e to the power of the scores:", np.exp(s).round(2), " softmax:", p.round(2))

# --- 4. The loss: minus the logarithm of what the right answer gets ----------------------------------------------------------------
for part in (0.9, 0.5, 0.1, 0.01):
    print(f"right answer gets {part:.2f}: loss {-np.log(part):.2f}")

# --- 5. Walking downhill: the loss is (w - 3) squared, the slope is 2 (w - 3) ----------------------------------------------------------
for rate, steps in ((0.1, 4), (1.1, 4)):
    w, path = 0.0, [0.0]
    for _ in range(steps):
        w -= rate * 2 * (w - 3)
        path.append(round(w, 2))
    print(f"learning rate {rate}: w goes", path)

# --- 6. Backpropagation on two weights: x -> times w1 -> ReLU -> times w2 -> prediction ---------------------------------------------------
x, target, w1, w2, rate = 2.0, 1.0, 1.0, 1.5, 0.05
h = max(0.0, w1 * x)
y = w2 * h
loss = (y - target) ** 2
dy = 2 * (y - target)                       # how does the loss change with the prediction?
dw2 = dy * h                                # prediction = w2 * h
dh = dy * w2
dw1 = dh * x                                # h = w1 * x, and the ReLU is open
print(f"forward: h = {h}, prediction = {y}, loss = {loss}")
print(f"backward: d loss / d prediction = {dy}, for w2 {dw2}, for h {dh}, for w1 {dw1}")
w1n, w2n = w1 - rate * dw1, w2 - rate * dw2
yn = w2n * max(0.0, w1n * x)
print(f"new weights: w1 = {w1n:.2f}, w2 = {w2n:.2f}   new prediction {yn:.2f}, new loss {(yn - target) ** 2:.2f}")
e = 0.001
print(f"check by trying it out: {((w2 * (w1 + e) * x - target) ** 2 - loss) / e:.2f} for w1")

# --- 7. Batches: how many steps are in one epoch? ---------------------------------------------------------------------------------------
print("50,000 pictures in batches of 64:", int(np.ceil(50000 / 64)), "steps in one epoch")

# --- 8. Adam: every weight gets its own step size -----------------------------------------------------------------------------------------
for g in (10.0, 0.01):
    m, v = 0.1 * g, 0.001 * g * g               # first step: a running mean of the slope, and of its square
    m, v = m / (1 - 0.9), v / (1 - 0.999)       # correct the start
    print(f"slope {g}: SGD step {0.001 * g:.5f}, Adam step {0.001 * m / (np.sqrt(v) + 1e-8):.5f}")

# --- 9. Five digits in a row have to be right --------------------------------------------------------------------------------------------------
print(f"0.98 to the power of 5 = {0.98 ** 5:.2f}")
