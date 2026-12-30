"""speed.py : the same transformer on the pixels and in the latent space. How long is one step?

  on the pixels       128 x 128 x 3, patches of 2 x 2: 4,096 tokens
  in the latent space   16 x 16 x 4, patches of 2 x 2:    64 tokens

What it needs:   torch
"""
import time

import torch

from dit import DiT

if __name__ == "__main__":
    text, t = torch.zeros(1, 512), torch.tensor([.5])
    for name, z, size in (("on the pixels", 3, 128), ("in the latent space", 4, 16)):
        net, x = DiT(z=z, size=size).eval(), torch.randn(1, z, size, size)
        with torch.no_grad():
            net(x, t, text)
            n, start = (3 if size == 128 else 50), time.time()
            for _ in range(n):
                net(x, t, text)
        s = (time.time() - start) / n
        print(f"{name:20s} {(size // 2) ** 2:5,} tokens  {1000 * s:8.1f} milliseconds for one step")
        first = s if size == 128 else first
    print(f"{first / s:.0f} times faster")
