"""A U-Net for flat pictures and for whole blocks: the same code, only one number changes (dims = 2 or 3).

What it needs:   torch
What to expect:  the shape after every step, and the number of parameters in 2D and in 3D
"""
import torch
from torch import nn


def two(dims, a, b):
    """Two convolutions, each with instance norm and leaky ReLU, as in nnU-Net."""
    conv = nn.Conv3d if dims == 3 else nn.Conv2d
    norm = nn.InstanceNorm3d if dims == 3 else nn.InstanceNorm2d
    return nn.Sequential(conv(a, b, 3, padding=1), norm(b, affine=True), nn.LeakyReLU(0.01),
                         conv(b, b, 3, padding=1), norm(b, affine=True), nn.LeakyReLU(0.01))


class UNet(nn.Module):
    """names: how many classes; w: channels on the first floor; three times half as large, three times back."""

    def __init__(self, names=3, w=16, dims=3):
        super().__init__()
        up = nn.ConvTranspose3d if dims == 3 else nn.ConvTranspose2d
        self.pool = nn.functional.max_pool3d if dims == 3 else nn.functional.max_pool2d
        self.down = nn.ModuleList([two(dims, 1, w), two(dims, w, 2 * w), two(dims, 2 * w, 4 * w)])
        self.floor = two(dims, 4 * w, 8 * w)
        self.up = nn.ModuleList(up(2 * c, c, 2, stride=2) for c in (4 * w, 2 * w, w))
        self.mix = nn.ModuleList(two(dims, 2 * c, c) for c in (4 * w, 2 * w, w))
        self.last = (nn.Conv3d if dims == 3 else nn.Conv2d)(w, names, 1)

    def forward(self, x):
        kept = []
        for block in self.down:                              # down: look, keep a copy, make it half as large
            x = block(x)
            kept.append(x)
            x = self.pool(x, 2)
        x = self.floor(x)
        for up, mix in zip(self.up, self.mix):               # up: twice as large, add the copy, look again
            x = mix(torch.cat([kept.pop(), up(x)], 1))
        return self.last(x)                                  # one map for every class


def size(net):
    """Counts the numbers that the network can learn."""
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    net = UNet()
    x = torch.zeros(1, 1, 40, 56, 40)
    print(f"{'block of the scan':20s}{list(x.shape[1:])}")
    for name, part in net.named_modules():                   # print the shape after every step
        if name in ("floor", "last") or (name.count(".") == 1 and not name.startswith("floor")):
            part.register_forward_hook(lambda m, i, o, n=name: print(f"{n:20s}{list(o.shape[1:])}"))
    net(x)
    print(f"3D: {size(net):,} parameters")
    print(f"2D: {size(UNet(dims=2)):,} parameters")
    print(f"one 3D convolution from 32 to 64 channels: (3 x 3 x 3 x 32 + 1) x 64 = {(27 * 32 + 1) * 64:,}")
    print(f"the same one in 2D:                        (3 x 3 x 32 + 1) x 64 = {(9 * 32 + 1) * 64:,}")
