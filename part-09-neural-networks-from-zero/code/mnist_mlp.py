"""A first digit classifier: the multilayer perceptron 784-128-10 with 101,770 weights, trained on MNIST.

What it does : 50,000 pictures to learn from, 10,000 to check in between, 10,000 for the final test
What it needs: numpy, torch and torchvision. It saves the trained network for parcels.py
What to expect: about 98 percent of the test digits are read correctly
Run          : python code/mnist_mlp.py
"""
import numpy as np
import torch
from torch import nn

from load_mnist import DATA, load

torch.manual_seed(0)
torch.set_num_threads(1)
x, y = [torch.from_numpy(v) for v in load(train=True)]
x_train, y_train, x_val, y_val = x[:50000], y[:50000], x[50000:], y[50000:]
x_test, y_test = [torch.from_numpy(v) for v in load(train=False)]

model = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))


def right(x, y):
    """The part of the pictures that is read correctly, in percent."""
    with torch.no_grad():
        return 100 * (model(x).argmax(dim=1) == y).float().mean().item()


if __name__ == "__main__":
    v = x_train[:64]
    print("one batch:", tuple(v.shape))
    for part in model:
        v = part(v)
        print(f"{part.__class__.__name__:7s} -> {tuple(v.shape)}  weights {sum(p.numel() for p in part.parameters()):,}")
    print(f"all weights: {sum(p.numel() for p in model.parameters()):,}")
    print(f"before the training: right for {right(x_val, y_val):.1f} % of the pictures")

    loss_function = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(1, 11):
        mixed = torch.randperm(len(x_train))
        total = 0
        for i in range(0, len(x_train), 64):
            pick = mixed[i: i + 64]
            loss = loss_function(model(x_train[pick]), y_train[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(pick)
        print(f"epoch {epoch:2d}  loss {total / len(x_train):.3f}  validation: right for {right(x_val, y_val):.1f} %")
    print(f"final test: right for {right(x_test, y_test):.2f} % of 10,000 pictures")
    torch.save(model.state_dict(), DATA / "mnist_mlp.pt")
    np.savez_compressed(DATA / "mnist_mlp.npz", **{k: v.numpy() for k, v in model.state_dict().items()})
    print("saved data/mnist_mlp.pt")
