"""Four building blocks, from ResNet to ConvNeXt-V2, with every shape and every weight counted.

What it does : builds the ResNet bottleneck, the MobileNet inverted residual, the ConvNeXt block and the ConvNeXt-V2 block,
               sends one map through each of them, and prints the shapes and the parameters
What it needs: torch
Run          : python code/blocks.py
"""
import torch
from torch import nn


class LayerNorm(nn.LayerNorm):
    """Normalises all channels of one place: mean 0 and spread 1. PyTorch wants the channels at the end, so we turn the map."""

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GRN(nn.Module):
    """Global Response Normalization: the channels compete with each other."""

    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        strength = x.norm(dim=(2, 3), keepdim=True)                      # step 1: one number for every channel
        share = strength / (strength.mean(dim=1, keepdim=True) + 1e-6)   # step 2: compare it with the mean of all channels
        return self.gamma * (x * share) + self.beta + x                  # step 3: strong ones up, weak ones down, plus a shortcut


class Bottleneck(nn.Module):
    """ResNet, 2015: wide, narrow, wide. The 3 x 3 convolution works on few channels."""

    def __init__(self, c, narrow):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, narrow, 1, bias=False), nn.BatchNorm2d(narrow), nn.ReLU(),
                                  nn.Conv2d(narrow, narrow, 3, padding=1, bias=False), nn.BatchNorm2d(narrow), nn.ReLU(),
                                  nn.Conv2d(narrow, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class InvertedResidual(nn.Module):
    """MobileNetV2, 2018: narrow, wide, narrow. In the wide part, every channel works alone (groups = channels)."""

    def __init__(self, c, times=6):
        super().__init__()
        wide = times * c
        self.body = nn.Sequential(nn.Conv2d(c, wide, 1, bias=False), nn.BatchNorm2d(wide), nn.ReLU6(),
                                  nn.Conv2d(wide, wide, 3, padding=1, groups=wide, bias=False), nn.BatchNorm2d(wide), nn.ReLU6(),
                                  nn.Conv2d(wide, c, 1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return x + self.body(x)


class ConvNeXtBlock(nn.Module):
    """ConvNeXt, 2022, and with grn=True ConvNeXt-V2, 2023."""

    def __init__(self, c, kernel=7, grn=True):
        super().__init__()
        self.alone = nn.Conv2d(c, c, kernel, padding=kernel // 2, groups=c)   # every channel works alone
        self.norm = LayerNorm(c)
        self.wide = nn.Conv2d(c, 4 * c, 1)                                    # the meeting: mix the channels
        self.grn = GRN(4 * c) if grn else nn.Identity()
        self.narrow = nn.Conv2d(4 * c, c, 1)

    def forward(self, x):
        y = self.norm(self.alone(x))
        y = self.grn(nn.functional.gelu(self.wide(y)))
        return x + self.narrow(y)


def count(model):
    """All weights and biases."""
    return sum(p.numel() for p in model.parameters())


def show(title, model, x):
    """Prints the shape after every layer with weights, and how many weights it has."""
    print(f"{title}: {tuple(x.shape)} goes in")
    def hook(layer, inputs, output):
        name = type(layer).__name__
        if isinstance(layer, nn.Conv2d):
            name += f" {layer.kernel_size[0]} x {layer.kernel_size[1]}" + (", every channel alone" if layer.groups > 1 else "")
        print(f"  {name:34s} {str(tuple(output.shape)):20s} {count(layer):>8,}")
    hooks = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.BatchNorm2d, nn.LayerNorm, GRN))]
    model(x)
    for h in hooks:
        h.remove()
    print(f"  all weights: {count(model):,}")


if __name__ == "__main__":
    show("ResNet bottleneck", Bottleneck(256, 64), torch.randn(1, 256, 56, 56))
    show("MobileNet inverted residual", InvertedResidual(24), torch.randn(1, 24, 56, 56))
    show("ConvNeXt-V2 block", ConvNeXtBlock(96), torch.randn(1, 96, 56, 56))
    x = torch.randn(1, 96, 56, 56)
    block = ConvNeXtBlock(96)
    print("in", tuple(x.shape), " out", tuple(block(x).shape))
