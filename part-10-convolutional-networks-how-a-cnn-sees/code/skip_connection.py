"""Why ResNet needs its shortcut: the same 58 layers, once without and once with skip connections.

What it does : trains three networks with 5,000 photos of CIFAR-10 for 15 epochs: 10 layers, 58 layers, 58 layers with skip connections
What it needs: numpy, torch, torchvision (for the download). About four minutes without a graphics card
What to expect: 58 layers without a shortcut learn nothing. With the shortcut, the same layers learn
Run          : python code/skip_connection.py
"""
import torch
from torch import nn

from load_cifar import load
from small_cnn import count, pictures


class Block(nn.Module):
    """Two convolutions. With skip=True, the input jumps over them and is added at the end."""

    def __init__(self, c, skip):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(c)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(c)
        self.skip = skip

    def forward(self, x):
        f = torch.relu(self.norm1(self.conv1(x)))
        f = self.norm2(self.conv2(f))
        if self.skip:
            f = f + x
        return torch.relu(f)


def network(blocks, skip, c=16):
    """One convolution, many blocks, the mean over all places, and a last layer with ten answers."""
    return nn.Sequential(nn.Conv2d(3, c, 3, stride=2, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         *[Block(c, skip) for _ in range(blocks)],
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10))


def train(model, x, y, epochs=15):
    """Returns the loss after every epoch."""
    optimiser = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0001)
    losses = []
    for _ in range(epochs):
        total = 0
        for pick in torch.randperm(len(x)).split(128):
            loss = nn.functional.cross_entropy(model(x[pick]), y[pick])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(pick)
        losses.append(round(total / len(x), 2))
    return losses


if __name__ == "__main__":
    torch.set_num_threads(1)
    x, y, _, _ = load()
    x, y = pictures(x[:5000]), torch.from_numpy(y[:5000]).long()
    for blocks, skip in ((4, False), (28, False), (28, True)):
        torch.manual_seed(0)
        model = network(blocks, skip)
        losses = train(model, x, y)
        print(f"{2 * blocks + 2} layers, {'with' if skip else 'without'} skip connections, {count(model):,} weights: loss {losses[0]} -> {losses[-1]}", flush=True)
        print("   ", losses, flush=True)
    print("guessing between ten answers has a loss of 2.30")
