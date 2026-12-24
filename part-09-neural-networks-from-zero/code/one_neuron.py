"""One single neuron learns to tell a handwritten zero from a handwritten one.

What it does : trains 784 weights and one bias with gradient descent, written in numpy, and shows the weights as a picture
What it needs: numpy, torchvision (only to download MNIST) and opencv-python (only to save the picture)
What to expect: at the start the neuron guesses. After 100 steps it is right for more than 99 percent of new digits
Run          : python code/one_neuron.py
"""
import cv2
import numpy as np

from load_mnist import DATA, load

x, y = load(train=True)
x_new, y_new = load(train=False)
keep, keep_new = y < 2, y_new < 2
x, y, x_new, y_new = x[keep], y[keep], x_new[keep_new], y_new[keep_new]
print("training pictures:", len(x), " new pictures:", len(x_new))

w, b = np.zeros(784), 0.0
rate = 0.5
for step in range(101):
    score = x @ w + b                                              # one number for every picture
    p = 1 / (1 + np.exp(-score))                                   # squeezed between 0 and 1: how sure is it that this is a one?
    loss = -np.mean(np.log(np.where(y == 1, p, 1 - p)))
    if step in (0, 1, 10, 100):
        right = np.mean((x_new @ w + b > 0) == (y_new == 1))
        print(f"step {step:3d}  loss {loss:.3f}  right for new digits {100 * right:.1f} %")
    w -= rate * (x.T @ (p - y)) / len(x)                           # one small step downhill for all the weights
    b -= rate * np.mean(p - y)

if __name__ == "__main__":
    picture = np.zeros((28, 28, 3))
    v = w.reshape(28, 28) / np.abs(w).max()
    picture[..., 2] = np.clip(v, 0, 1) * 255                       # red: ink here speaks for a one
    picture[..., 0] = np.clip(-v, 0, 1) * 255                      # blue: ink here speaks for a zero
    cv2.imwrite(str(DATA / "weights_zero_one.png"), cv2.resize(picture.astype(np.uint8), (280, 280), interpolation=cv2.INTER_NEAREST))
    print("saved data/weights_zero_one.png")
