"""Two questions: how do we start, and how do we walk? Initialisation, and SGD against Adam.

What it does : trains the network 784-128-128-128-10 with different start weights, and with two optimisers
What it needs: numpy, torch and torchvision
What to expect: with zeros the network never learns. Weights that are too large make a wild start. The method of He works.
               Adam is quicker than SGD at the beginning
Run          : python code/start_and_optimiser.py
"""
import torch
from torch import nn

from load_mnist import load

torch.set_num_threads(1)
x, y = [torch.from_numpy(v) for v in load(train=True)]
x_val, y_val = x[50000:], y[50000:]
x, y = x[:50000], y[:50000]


def network(start):
    """Three hidden layers. `start` says how the first weights are chosen."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
                          nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 10))
    for layer in model:
        if isinstance(layer, nn.Linear):
            nn.init.zeros_(layer.bias)
            if start == "zeros":
                nn.init.zeros_(layer.weight)
            elif start == "too large":
                nn.init.normal_(layer.weight, std=1.0)
            else:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    return model


def train(model, optimiser, steps=782):
    """One epoch. Returns the loss of every step."""
    order, history = torch.randperm(len(x), generator=torch.Generator().manual_seed(1)), []
    for i in range(steps):
        pick = order[i * 64: (i + 1) * 64]
        loss = nn.functional.cross_entropy(model(x[pick]), y[pick])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        history.append(loss.item())
    return history


def right(model):
    with torch.no_grad():
        return 100 * (model(x_val).argmax(1) == y_val).float().mean().item()


if __name__ == "__main__":
    for start in ("zeros", "too large", "He"):
        model = network(start)
        h = train(model, torch.optim.SGD(model.parameters(), lr=0.05))
        print(f"start {start:9s}: first loss {h[0]:8.2f}, after one epoch right for {right(model):.1f} %")
    for name in ("SGD", "Adam"):
        model = network("He")
        optimiser = torch.optim.SGD(model.parameters(), lr=0.01) if name == "SGD" else torch.optim.Adam(model.parameters(), lr=0.001)
        h = train(model, optimiser)
        print(f"{name:4s}: loss after 100 steps {sum(h[90:110]) / 20:.2f}, after one epoch right for {right(model):.1f} %")
