"""A neural network with two layers, from zero, only with numpy.

What it does : learns to read 1,797 small handwritten digits of 8 x 8 pixels: 64 numbers in, 32 hidden neurons, 10 scores out
What it needs: numpy and scikit-learn (only for the digits)
What to expect: the loss falls from 2.3 to almost zero, and about 91 percent of the new digits are read correctly
Run          : python code/two_layer_numpy.py
"""
import numpy as np
from sklearn.datasets import load_digits

# --- 1. The data: pictures and answers. The last 360 pictures are only for the test -----------------------------------------
digits = load_digits()
x, y = digits.data / 16, digits.target
x_train, y_train, x_test, y_test = x[:1437], y[:1437], x[1437:], y[1437:]

# --- 2. The network starts with small random weights -----------------------------------------------------------------------------
rng = np.random.default_rng(0)
W1 = rng.normal(0, np.sqrt(2 / 64), (64, 32))
b1 = np.zeros(32)
W2 = rng.normal(0, np.sqrt(2 / 32), (32, 10))
b2 = np.zeros(10)
START = [v.copy() for v in (W1, b1, W2, b2)]                       # the PyTorch script starts from the same numbers


def forward(x):
    """From the pixels to the ten scores. Also returns the step in between, the hidden layer."""
    h = np.maximum(0, x @ W1 + b1)                                 # layer 1, then ReLU
    return h, h @ W2 + b2                                          # layer 2


def softmax(s):
    """Turn scores into parts of one hundred percent."""
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def loss_of(x, y):
    """The cross-entropy loss: minus the logarithm of the part that the right answer gets."""
    p = softmax(forward(x)[1])
    return -np.mean(np.log(p[np.arange(len(y)), y]))


def backward(x, y):
    """Backpropagation: how does the loss change with every single weight?"""
    h, s = forward(x)
    error = softmax(s)                                             # what the network says ...
    error[np.arange(len(y)), y] -= 1                               # ... minus what it should say: the mistake
    dW2 = h.T @ error / len(y)                                     # the slope for the second layer
    back = (error @ W2.T) * (h > 0) / len(y)                       # back through ReLU: only neurons that were awake
    dW1 = x.T @ back                                               # the slope for the first layer
    return dW1, back.sum(axis=0), dW2, error.sum(axis=0) / len(y)


def right(x, y):
    """The part of the pictures that is read correctly."""
    return np.mean(forward(x)[1].argmax(axis=1) == y)


# --- 3. The training loop -----------------------------------------------------------------------------------------------------------
rate, batch = 0.5, 32
if __name__ == "__main__":
    print("weights:", W1.size + b1.size + W2.size + b2.size)
    g = backward(x_train[:32], y_train[:32])[0][20, 5]             # check one number of the gradient by trying it out
    W1[20, 5] += 1e-5
    up = loss_of(x_train[:32], y_train[:32])
    W1[20, 5] -= 2e-5
    down = loss_of(x_train[:32], y_train[:32])
    W1[20, 5] += 1e-5
    print(f"one number of the gradient: {g:.6f}  by trying it out: {(up - down) / 2e-5:.6f}")
    print(f"start      loss {loss_of(x_train, y_train):.3f}  right for new digits {100 * right(x_test, y_test):.1f} %")
    order = np.random.default_rng(1)
    for epoch in range(1, 31):
        mixed = order.permutation(len(x_train))
        for i in range(0, len(x_train), batch):
            pick = mixed[i: i + batch]
            dW1, db1, dW2, db2 = backward(x_train[pick], y_train[pick])
            W1 -= rate * dW1
            b1 -= rate * db1
            W2 -= rate * dW2
            b2 -= rate * db2
        if epoch in (1, 2, 5, 10, 30):
            print(f"epoch {epoch:2d}   loss {loss_of(x_train, y_train):.3f}  right for new digits {100 * right(x_test, y_test):.1f} %")
