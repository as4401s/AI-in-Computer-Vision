"""Three learning rates, one network: too small, good, and too large.

What it does : trains the two-layer network of two_layer_numpy.py again and again, with different learning rates
What it needs: numpy and scikit-learn
What to expect: a tiny rate learns, but very slowly. A huge rate jumps around and never arrives
Run          : python code/learning_rate.py
"""
import numpy as np

import two_layer_numpy as net


def train(rate, epochs=20):
    """Start from the same numbers, train, and return the loss after every epoch."""
    net.W1, net.b1, net.W2, net.b2 = [v.copy() for v in net.START]
    order, history = np.random.default_rng(1), [net.loss_of(net.x_train, net.y_train)]
    for _ in range(epochs):
        mixed = order.permutation(len(net.x_train))
        for i in range(0, len(mixed), 32):
            pick = mixed[i: i + 32]
            for weight, slope in zip((net.W1, net.b1, net.W2, net.b2), net.backward(net.x_train[pick], net.y_train[pick])):
                weight -= rate * slope
        history.append(net.loss_of(net.x_train, net.y_train))
    return history


if __name__ == "__main__":
    np.seterr(all="ignore")
    for rate in (0.001, 0.5, 5.0):
        h = train(rate)
        print(f"learning rate {rate}: loss {h[0]:.2f} -> after 1 epoch {h[1]:.2f} -> after 20 epochs {h[-1]:.2f}"
              f"   right {100 * net.right(net.x_test, net.y_test):.0f} %")
