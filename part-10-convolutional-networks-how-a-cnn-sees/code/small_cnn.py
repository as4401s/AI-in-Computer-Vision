"""A small convolutional network against a network without convolution, on the colour photos of CIFAR-10.

What it does : prints the shape after every layer, trains both networks with the same photos, compares them,
               and saves the small network
What it needs: numpy, torch, torchvision (for the download). About six minutes without a graphics card
What to expect: both networks have about 114,000 weights, but the convolutional one is right far more often
Run          : python code/small_cnn.py
"""
import time

import numpy as np
import torch
from torch import nn

from load_cifar import DATA, NAMES, load


def small_cnn():
    """Three times: look with 3 x 3 filters, bend, make the picture half as large. Then one last layer decides."""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(128 * 4 * 4, 10))


def no_convolution():
    """The network of video 9: every neuron looks at every pixel. 37 neurons give the same number of weights."""
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 37), nn.ReLU(), nn.Linear(37, 10))


def count(model):
    """How many numbers does the network learn?"""
    return sum(p.numel() for p in model.parameters())


def right(model, x, y):
    """The part of the photos that gets the right name, in percent."""
    model.eval()
    with torch.no_grad():
        ok = sum((model(x[i: i + 500]).argmax(dim=1) == y[i: i + 500]).sum().item() for i in range(0, len(x), 500))
    return 100 * ok / len(x)


def train(model, x, y, x_val, y_val, epochs=12):
    """The training loop of video 9. In every epoch, half of the photos are mirrored by chance."""
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
        if epoch == epochs - 2:                       # smaller steps for the last three epochs
            optimiser.param_groups[0]["lr"] = 0.0002
        model.train()
        t, total, mixed = time.time(), 0, torch.randperm(len(x))
        for i in range(0, len(x), 64):
            pick = mixed[i: i + 64]
            v = x[pick]
            mirror = torch.rand(len(v)) < 0.5
            v[mirror] = v[mirror].flip(3)
            loss = loss_function(model(v), y[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(pick)
        print(f"  epoch {epoch:2d}  loss {total / len(x):.3f}  validation {right(model, x_val, y_val):.1f} %  "
              f"({time.time() - t:.0f} s)", flush=True)


def pictures(x):
    """Photos as PyTorch wants them: colour first, numbers from -1 to 1."""
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 127.5 - 1


if __name__ == "__main__":
    torch.manual_seed(0)
    x, y, x_test, y_test = load()
    x, y, x_test, y_test = pictures(x), torch.from_numpy(y).long(), pictures(x_test), torch.from_numpy(y_test).long()
    x_train, y_train, x_val, y_val = x[:45000], y[:45000], x[45000:], y[45000:]

    model = small_cnn()
    v = x_train[:1]
    print("one photo      ", tuple(v.shape))
    for part in model:
        v = part(v)
        print(f"{part.__class__.__name__:10s} ->  {str(tuple(v.shape)):18s} weights {count(part):,}")
    print(f"all weights: {count(model):,}")

    results = {}
    for name, net in (("without convolution", no_convolution()), ("with convolution", model)):
        print(f"{name}, {count(net):,} weights")
        train(net, x_train, y_train, x_val, y_val)
        results[name] = right(net, x_test, y_test)
        print(f"  final test: right for {results[name]:.1f} % of 10,000 photos", flush=True)
    torch.save(model.state_dict(), DATA / "small_cnn.pt")
    print("saved data/small_cnn.pt")
