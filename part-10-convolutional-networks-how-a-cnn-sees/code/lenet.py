"""LeNet-5 of 1998 on handwritten digits, and the test that broke our network in video 9: move the digit.

What it does : prints the shape after every layer, trains LeNet-5 on MNIST, moves the test digits to the side,
               and compares it with the network 784, 128, 10 and with a network that has only convolutions
What it needs: numpy, torch, torchvision (for the download). About eight minutes without a graphics card
What to expect: LeNet-5 reads about 99 percent, and it loses much less when a digit moves
Run          : python code/lenet.py
"""
import numpy as np
import torch
from torch import nn

from load_mnist import DATA, load
from small_cnn import count, right


def lenet():
    """LeNet-5 with ReLU, as it is usually written today. The original used another bend."""
    return nn.Sequential(
        nn.Conv2d(1, 6, kernel_size=5, padding=2), nn.ReLU(), nn.AvgPool2d(2),
        nn.Conv2d(6, 16, kernel_size=5), nn.ReLU(), nn.AvgPool2d(2),
        nn.Conv2d(16, 120, kernel_size=5), nn.ReLU(), nn.Flatten(),
        nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))


def mlp():
    """The network of video 9, with 101,770 weights."""
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def only_convolution():
    """No layer knows a place: at the end, the mean over all places goes to the last layer."""
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10))


def move(x, pixels):
    """Moves every picture to the right. The ink that leaves the picture is gone, the free part is black."""
    if pixels == 0:
        return x
    y = torch.zeros_like(x)
    y[:, :, :, pixels:] = x[:, :, :, :-pixels]
    return y


if __name__ == "__main__":
    torch.set_num_threads(1)
    (x, y), (x_test, y_test) = load(train=True), load(train=False)
    x, x_test = [torch.from_numpy(v).view(-1, 1, 28, 28) for v in (x, x_test)]
    y, y_test = torch.from_numpy(y), torch.from_numpy(y_test)
    x_train, y_train = x[:50000], y[:50000]
    v = x_train[:1]
    print("one digit      ", tuple(v.shape))
    for part in lenet():
        v = part(v)
        print(f"{part.__class__.__name__:10s} ->  {str(tuple(v.shape)):18s} weights {count(part):,}")
    for name, build in {"784, 128, 10": mlp, "LeNet-5": lenet, "only convolution": only_convolution}.items():
        torch.manual_seed(0)
        net = build()
        optimiser = torch.optim.Adam(net.parameters(), lr=0.001)
        for epoch in range(10):                       # the same training as in video 9
            net.train()
            for pick in torch.randperm(len(x_train)).split(64):
                loss = nn.functional.cross_entropy(net(x_train[pick]), y_train[pick])
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
        moved = "  ".join(f"{p} px {right(net, move(x_test, p), y_test):.1f} %" for p in (0, 1, 2, 3, 4))
        print(f"{name:17s} {count(net):>7,} weights   moved by  {moved}", flush=True)
        torch.save(net.state_dict(), DATA / f"{name.replace(', ', '_').replace(' ', '_')}.pt")
