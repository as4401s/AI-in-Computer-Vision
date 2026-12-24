"""The two networks of Video 1, with the shape after every block and the number of parameters.

What it does : builds the small network for handwritten digits, and counts the Vision Transformer ViT-B/16
What it needs: PyTorch
What to expect: 25,578 parameters for the small network, 86,567,656 for ViT-B/16
Run          : python code/networks.py
"""
import torch
from torch import nn


class SmallNet(nn.Module):
    """Two blocks and a head. The input is a colour picture of 32 by 32 pixels."""

    def __init__(self):
        super().__init__()
        self.block1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)    # 16 filters look at 3 colours
        self.block2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)   # 32 filters look at 16 pictures
        self.relu = nn.ReLU()                                       # below zero becomes zero
        self.pool = nn.MaxPool2d(2)                                 # keep the largest of four neighbours
        self.head = nn.Linear(32 * 8 * 8, 10)                       # ten answers, one for each digit

    def forward(self, x, show=False):
        steps = [("input", x)]
        x = self.relu(self.block1(x)); steps.append(("block one", x))
        x = self.pool(x);              steps.append(("pooling", x))
        x = self.relu(self.block2(x)); steps.append(("block two", x))
        x = self.pool(x);              steps.append(("pooling", x))
        x = self.head(x.flatten(1));   steps.append(("head", x))
        if show:
            for name, value in steps:
                print(f"{name:<10} {' x '.join(map(str, value.shape[1:]))}")
        return x


def count(module):
    """Number of parameters of a network or of one of its parts."""
    return sum(p.numel() for p in module.parameters())


def vit_b16():
    """Parameters of ViT-B/16, part by part: 12 blocks, tokens of 768 numbers, 197 tokens, 1,000 names."""
    d, mlp = 768, 3072
    patches = 3 * 16 * 16 * d + d                       # one patch of 768 numbers becomes a token
    extra = d + 197 * d                                 # the answer token, and one position note per token
    attention = 4 * (d * d + d)                         # query, key, value and output
    think = (d * mlp + mlp) + (mlp * d + d)             # the small network inside each block
    norms = 2 * (2 * d)                                 # two normalisation layers
    block = attention + think + norms
    head = 2 * d + (d * 1000 + 1000)                    # last normalisation and the 1,000 names
    return patches, extra, block, head


if __name__ == "__main__":
    net = SmallNet()
    print("SMALL NETWORK")
    net(torch.zeros(1, 3, 32, 32), show=True)           # one empty picture is enough to see the shapes
    print(f"parameters: {count(net.block1):,} + {count(net.block2):,} + {count(net.head):,} = {count(net):,}")

    # The same network in the short way of the video: one layer after the other.
    net = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 10))
    print("\nTHE SAME NETWORK, WRITTEN IN THE SHORT WAY")
    x = torch.zeros(1, 3, 32, 32)
    for layer in net:
        x = layer(x)
        print(type(layer).__name__, list(x.shape))
    print(f"parameters: {count(net):,}")

    patches, extra, block, head = vit_b16()
    total = patches + extra + 12 * block + head
    print("\nVISION TRANSFORMER ViT-B/16")
    print("input      3 x 224 x 224")
    print("tokens     197 x 768   (14 x 14 patches and one answer token)")
    print(f"one block  {block:,} parameters, twelve of them")
    print(f"parameters: {total:,}")
    print(f"that is {total // count(net):,} times the small network")
