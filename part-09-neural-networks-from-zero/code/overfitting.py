"""Overfitting: a network that learns by heart.

What it does : trains the same network once with only 200 pictures, and once with 50,000 pictures
What it needs: numpy, torch and torchvision
What to expect: with 200 pictures the training loss goes to zero, but the validation loss turns around and climbs.
               With 50,000 pictures both stay close together
Run          : python code/overfitting.py
"""
import torch
from torch import nn

from load_mnist import load

torch.set_num_threads(1)
x, y = [torch.from_numpy(v) for v in load(train=True)]
x_val, y_val = x[50000:], y[50000:]


def train(number, epochs, seed=0):
    """Train with the first `number` pictures. Returns training loss, validation loss and the two results after every epoch."""
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    a, b, history = x[:number], y[:number], []
    for _ in range(epochs):
        order = torch.randperm(number)
        for i in range(0, number, 64):
            pick = order[i: i + 64]
            optimiser.zero_grad()
            nn.functional.cross_entropy(model(a[pick]), b[pick]).backward()
            optimiser.step()
        with torch.no_grad():
            s, v = model(a), model(x_val)
            history.append([nn.functional.cross_entropy(s, b).item(), nn.functional.cross_entropy(v, y_val).item(),
                            100 * (s.argmax(1) == b).float().mean().item(), 100 * (v.argmax(1) == y_val).float().mean().item()])
    return history


if __name__ == "__main__":
    h = train(200, 200)
    best = min(range(len(h)), key=lambda i: h[i][1])
    for e in (0, 9, best, 199):
        print(f"200 pictures, epoch {e + 1:3d}: training loss {h[e][0]:.3f}, validation loss {h[e][1]:.3f},"
              f"  right {h[e][2]:.0f} % and {h[e][3]:.1f} %")
    print("the validation loss is best after epoch", best + 1)
    h = train(50000, 5)
    print(f"50,000 pictures, epoch 5: training loss {h[-1][0]:.3f}, validation loss {h[-1][1]:.3f},  right {h[-1][2]:.1f} % and {h[-1][3]:.1f} %")
