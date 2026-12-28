"""A small U-Net in PyTorch: down four floors, up again, and a short cut on every floor.

What it needs:   torch
What to expect:  the shape after every step, and the number of parameters, with and without the short cuts
"""
import torch
from torch import nn


def two(a, b):
    """Two 3 x 3 convolutions, each with batch norm and ReLU: the brick of every U-Net."""
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class UNet(nn.Module):
    """names: how many classes; w: channels on the first floor; skip=False switches the short cuts off."""

    def __init__(self, names=2, w=16, skip=True):
        super().__init__()
        self.skip = skip
        self.down = nn.ModuleList([two(1, w), two(w, 2 * w), two(2 * w, 4 * w)])
        self.floor = two(4 * w, 8 * w)
        self.up = nn.ModuleList(nn.ConvTranspose2d(2 * c, c, 2, stride=2) for c in (4 * w, 2 * w, w))
        self.mix = nn.ModuleList(two(2 * c, c) for c in (4 * w, 2 * w, w))
        self.last = nn.Conv2d(w, names, 1)

    def forward(self, x):
        kept = []
        for block in self.down:                              # down: look, keep a copy, make it half as large
            x = block(x)
            kept.append(x)
            x = nn.functional.max_pool2d(x, 2)
        x = self.floor(x)
        for up, mix in zip(self.up, self.mix):               # up: twice as large, add the copy, look again
            x = up(x)
            copy = kept.pop() if self.skip else torch.zeros_like(x)
            x = mix(torch.cat([copy, x], 1))
        return self.last(x)                                  # one map for every class


if __name__ == "__main__":
    net = UNet()
    x = torch.zeros(1, 1, 256, 256)
    print(f"{'photo':28s}{list(x.shape[1:])}")
    for name, part in net.named_modules():                   # print the shape after every step
        if name in ("floor", "last") or (name.count(".") == 1 and not name.startswith("floor")):
            part.register_forward_hook(lambda m, i, o, n=name: print(f"{n:28s}{list(o.shape[1:])}"))
    net(x)
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters")
    big = UNet(2, 64)
    print(f"with 64 channels on the first floor: {sum(p.numel() for p in big.parameters()):,}")
