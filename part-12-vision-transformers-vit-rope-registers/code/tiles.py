"""FlashAttention in small: attention tile by tile, without ever writing down the whole table.

What it does : 1. shows with three numbers that softmax can be calculated in pieces
               2. compares the whole table, our tiles, and the ready function of PyTorch: same result, other time and memory
What it needs: torch
Run          : python code/tiles.py
"""
import math
import time

import torch


def table(q, k, v):
    """The simple way: write down the whole table, one row and one column for every token."""
    scores = q @ k.T / math.sqrt(q.shape[1])
    return scores.softmax(dim=1) @ v


def tiled(q, k, v, size=256):
    """The FlashAttention idea: one small tile after the other. Two notes are enough: the sum and the result so far."""
    out = torch.empty_like(q)
    for i in range(0, len(q), size):
        total, result, top = 0, 0, -math.inf
        for j in range(0, len(k), size):
            tile = q[i:i + size] @ k[j:j + size].T / math.sqrt(q.shape[1])
            new = tile.amax(1, keepdim=True).clamp(min=top)          # the largest score so far, keeps exp() small
            old, e = (top - new).exp(), (tile - new).exp()
            total = total * old + e.sum(1, keepdim=True)
            result = result * old + e @ v[j:j + size]
            top = new
        out[i:i + size] = result / total
    return out


def ready(q, k, v):
    """One line of PyTorch. It chooses the fastest way for your computer by itself."""
    q, k, v = q[None], k[None], v[None]                        # the function wants one more axis
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)[0]


def milliseconds(f, *x, times=3):
    t = []
    for _ in range(times):
        start = time.perf_counter()
        y = f(*x)
        t.append(1000 * (time.perf_counter() - start))
    return min(t), y


if __name__ == "__main__":
    torch.set_num_threads(1)
    # 1. Softmax in pieces: first tile 2 and 1, second tile 5 (these are the numbers after exp)
    total = 2 + 1
    print("after the first tile :", [f"{a}/{total}" for a in (2, 1)])
    total += 5
    print("after the second tile:", [f"{a}/{total}" for a in (2, 1, 5)])

    # 2. The real thing: one head with 64 numbers for every token
    for tokens, side in ((196, 224), (3136, 896), (12544, 1792)):
        torch.manual_seed(0)
        q, k, v = torch.randn(3, tokens, 64)
        a, one = milliseconds(table, q, k, v)
        b, two = milliseconds(tiled, q, k, v)
        c, three = milliseconds(ready, q, k, v)
        print(f"{side} x {side} pixels, {tokens:,} tokens, table with {tokens * tokens:,} numbers")
        print(f"  whole table {a:7.1f} ms, {4 * tokens ** 2 / 1e6:6.1f} MB   tiles {b:7.1f} ms, {4 * min(256, tokens) ** 2 / 1e6:.2f} MB   PyTorch {c:7.1f} ms   "
              f"largest difference {max((one - two).abs().max(), (one - three).abs().max()):.6f}")
