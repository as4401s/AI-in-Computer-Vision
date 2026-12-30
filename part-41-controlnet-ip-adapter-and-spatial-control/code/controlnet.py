"""controlnet.py : a frozen painter, a trainable copy, and zero convolutions between them.

  the painter    stays exactly as it is. No number in it changes.
  the copy       starts as a copy of the first blocks of the painter. It sees the line drawing, and it may learn.
  zero layers    connect both. Their weights start at zero, so at the start the copy says nothing, and nothing gets broken.

In a U-Net with pictures, the zero layers are convolutions of 1 x 1. Our painter has tokens, and there a 1 x 1 convolution is a linear layer.

What it needs:   torch, data/out/painter.pt
"""
import copy

import torch
from torch import nn

from dit import DiT, count
from pictures import DATA


def zero(layer):
    """All weights are zero: whatever goes in, zero comes out. But it can learn."""
    nn.init.zeros_(layer.weight), nn.init.zeros_(layer.bias)
    return layer


class ControlNet(nn.Module):
    def __init__(self, painter, blocks=3, n=256):
        super().__init__()
        self.copy = copy.deepcopy(painter)                                        # the trainable copy
        self.copy.blocks = self.copy.blocks[:blocks]                              # only the first blocks
        del self.copy.norm, self.copy.ada, self.copy.last
        self.copy.requires_grad_(True)
        size = (1, 16, 32, 64, 128)
        self.look = nn.Sequential(*[m for a, b in zip(size, size[1:]) for m in (nn.Conv2d(a, b, 3, 2, 1), nn.SiLU())])      # 128 x 128 becomes 8 x 8
        self.zero_in = zero(nn.Linear(size[-1], n))
        self.zero_out = nn.ModuleList([zero(nn.Linear(n, n)) for _ in range(blocks)])

    def forward(self, x, t, text, drawing, strength=1.):
        x, c = self.copy.start(x, t, text)
        x = x + self.zero_in(self.look(drawing).flatten(2).transpose(1, 2))    # the drawing comes in
        out = []
        for block, z in zip(self.copy.blocks, self.zero_out):
            x = block(x, c)
            out.append(strength * z(x))        # and goes to the painter, through a zero layer
        return out


class Controlled(nn.Module):
    """The painter with a ControlNet, with an IP-Adapter, or with both. It looks like one network, so `loss` and `paint` from flow.py work without a change."""
    def __init__(self, painter, control=None, drawing=None, strength=1., adapter=None, example=None, like=1.):
        super().__init__()
        self.painter, self.control, self.drawing, self.strength = painter, control, drawing, strength
        self.adapter, self.example, self.like = adapter, example, like            # the IP-Adapter, see ip_adapter.py

    def no_text(self, text):
        return self.painter.no_text(text)

    def forward(self, x, t, text):
        add = image = ()
        if self.control is not None:
            d = self.drawing.repeat(len(x) // len(self.drawing), 1, 1, 1)         # guidance asks twice, with the same drawing
            add = self.control(x, t, text, d, self.strength)
        if self.adapter is not None:
            e = self.example
            if len(x) == 2 * len(e):                                              # guidance: the second half gets no example
                e = torch.cat([e, torch.zeros_like(e)])
            image = self.adapter(e, self.like)
        return self.painter(x, t, text, add, image)


def painter():
    """The finished painter from part 40, frozen."""
    net = DiT()
    d = torch.load(DATA / "out" / "painter.pt", weights_only=True)
    size = d.pop("size")
    net.load_state_dict({k: v.float() for k, v in d.items()})
    return net.eval().requires_grad_(False), size


if __name__ == "__main__":
    net, size = painter()
    control = ControlNet(net)
    x, t, text, drawing = torch.randn(2, 4, 16, 16), torch.tensor([.3, .7]), torch.randn(2, 512), torch.rand(2, 1, 128, 128)
    print(f"the painter: {count(net):,} numbers, frozen. The ControlNet: {count(control):,} numbers, they learn.")
    alone, both = net(x, t, text), Controlled(net, control, drawing)(x, t, text)
    print(f"before the training, the ControlNet changes the picture by {(alone - both).abs().max():.1f}")
    ((both - 1) ** 2).mean().backward()
    print(f"but the zero layers can learn: the size of their gradient is {control.zero_out[2].weight.grad.norm():.4f}")
    print(f"and the copy itself has to wait for one step: {control.copy.blocks[0].ask.weight.grad.norm():.1f}")
