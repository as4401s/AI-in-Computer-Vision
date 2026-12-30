"""dit.py : the painter from part 40, a small Diffusion Transformer. New here are two ears:

  add      after a block, something can be added from outside (for the ControlNet)
  image    in the attention of a block, the tokens can also look at an example picture (for the IP-Adapter)

  latent 16 x 16 x 4   ->   64 patches of 2 x 2   ->   64 tokens with 256 numbers   ->   6 blocks   ->   64 patches   ->   16 x 16 x 4

Every block hears the time and the text through adaLN-Zero: they decide how to shift, how to scale, and how much of the block we use.
At the start of the training, "how much" is zero, so every block does nothing, and the training is calm.

What it needs:   torch
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, n, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(n, elementwise_affine=False)
        self.ask, self.out = nn.Linear(n, 3 * n), nn.Linear(n, n)
        self.think = nn.Sequential(nn.Linear(n, 4 * n), nn.GELU(), nn.Linear(4 * n, n))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(n, 6 * n))
        nn.init.zeros_(self.ada[1].weight), nn.init.zeros_(self.ada[1].bias)      # the "Zero" in adaLN-Zero

    def attention(self, x, image=None):
        b, k, n = x.shape
        q, w, v = self.ask(x).reshape(b, k, 3, self.heads, n // self.heads).permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, w, v)
        if image is not None:        # the IP-Adapter: the same question q, but new keys and values
            keys, values, strength = image
            z = z + strength * F.scaled_dot_product_attention(q, keys, values)
        return self.out(z.transpose(1, 2).reshape(b, k, n))

    def forward(self, x, c, image=None):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c)[:, None].chunk(6, 2)
        x = x + gate1 * self.attention(self.norm(x) * (1 + scale1) + shift1, image)
        x = x + gate2 * self.think(self.norm(x) * (1 + scale2) + shift2)
        return x


def waves(t, n=256):
    """The time as many slow and fast waves, like the clock in the last video."""
    f = torch.exp(-math.log(10000) * torch.arange(n // 2) / (n // 2))
    a = 1000 * t[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class DiT(nn.Module):
    def __init__(self, z=4, size=16, patch=2, n=256, depth=6, heads=4, words=512):
        super().__init__()
        self.patch, self.side = patch, size // patch
        self.first = nn.Conv2d(z, n, patch, patch)                                # every patch becomes a token
        self.place = nn.Parameter(torch.randn(1, self.side ** 2, n) * .02)        # where the patch is
        self.time = nn.Sequential(nn.Linear(256, n), nn.SiLU(), nn.Linear(n, n))
        self.text = nn.Linear(words, n)
        self.empty = nn.Parameter(torch.zeros(words))                             # "no text"
        self.blocks = nn.ModuleList([Block(n, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(n, elementwise_affine=False)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(n, 2 * n))
        self.last = nn.Linear(n, patch * patch * z)
        for p in (self.ada[1].weight, self.ada[1].bias, self.last.weight, self.last.bias):
            nn.init.zeros_(p)

    def no_text(self, text):
        return self.empty.expand_as(text)

    def start(self, x, t, text):
        """The tokens, and what every block hears: the time and the text."""
        return self.first(x).flatten(2).transpose(1, 2) + self.place, self.time(waves(t)) + self.text(text)

    def forward(self, x, t, text, add=(), image=()):
        x, c = self.start(x, t, text)
        for k, block in enumerate(self.blocks):
            x = block(x, c, image[k] if image else None)
            if k < len(add):
                x = x + add[k]                                                    # the ControlNet speaks here
        shift, scale = self.ada(c)[:, None].chunk(2, 2)
        x = self.last(self.norm(x) * (1 + scale) + shift)                         # 16 numbers for every token
        b, s, p = len(x), self.side, self.patch
        x = x.reshape(b, s, s, p, p, -1).permute(0, 5, 1, 3, 2, 4).reshape(b, -1, s * p, s * p)
        return x


def count(net):
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    net = DiT()
    y = net(torch.randn(1, 4, 16, 16), torch.tensor([.5]), torch.zeros(1, 512))
    print(f"a latent {tuple(y.shape)}, learned numbers: {count(net):,}")
