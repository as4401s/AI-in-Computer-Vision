"""Parameters and speed: a normal convolution, the depthwise way, and attention, for larger and larger pictures.

What it does : 1. counts the weights of five layers that all turn 96 maps into 96 maps, and measures their time
               2. makes the picture larger, and measures one ConvNeXt block against one attention layer
What it needs: torch
Run          : python code/speed.py
"""
import time

import torch
from torch import nn

from blocks import Bottleneck, ConvNeXtBlock, InvertedResidual, count


def milliseconds(layer, x, times=15):
    """The middle one of several measurements, after a short warm-up."""
    layer.eval()
    t = []
    with torch.no_grad():
        for _ in range(times + 3):
            start = time.perf_counter()
            layer(x)
            t.append(1000 * (time.perf_counter() - start))
    return sorted(t[3:])[times // 2]


class Attention(nn.Module):
    """Every place looks at every other place (video 12 explains it)."""

    def __init__(self, c, heads=3):
        super().__init__()
        self.heads, self.ask, self.out = heads, nn.Linear(c, 3 * c), nn.Linear(c, c)

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.ask(x.flatten(2).transpose(1, 2)).view(n, h * w, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        y = nn.functional.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(n, h * w, c)).transpose(1, 2).view(n, c, h, w)


if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_num_threads(1)
    x = torch.randn(1, 96, 56, 56)
    print("96 maps in, 96 maps out, 56 x 56 places")
    normal = nn.Conv2d(96, 96, kernel_size=3, padding=1)

    alone = nn.Conv2d(96, 96, kernel_size=3, padding=1, groups=96)     # every channel works alone
    meeting = nn.Conv2d(96, 96, kernel_size=1)                         # one place, all channels
    for name, layer in (("normal 3 x 3", normal), ("normal 7 x 7", nn.Conv2d(96, 96, 7, padding=3)),
                        ("depthwise 3 x 3, then 1 x 1", nn.Sequential(alone, meeting)),
                        ("depthwise 7 x 7, then 1 x 1", nn.Sequential(nn.Conv2d(96, 96, 7, padding=3, groups=96), nn.Conv2d(96, 96, 1))),
                        ("ResNet bottleneck, 24 inside", Bottleneck(96, 24)), ("MobileNet block, 576 inside", InvertedResidual(96)),
                        ("ConvNeXt-V2 block, 384 inside", ConvNeXtBlock(96))):
        print(f"  {name:30s} {count(layer):>8,} weights  {milliseconds(layer, x):6.2f} ms")
    print("a larger and larger picture, cut into patches of 16 x 16 pixels")
    conv, look = ConvNeXtBlock(96), Attention(96)
    for side in (224, 448, 896, 1792):
        n = side // 16
        x = torch.randn(1, 96, n, n)
        times = 15 if n < 100 else 3
        print(f"  {side:>4} x {side:<4} {n * n:>6,} places  {n ** 4:>11,} pairs   ConvNeXt block {milliseconds(conv, x, times):7.1f} ms   attention {milliseconds(look, x, times):8.1f} ms")
