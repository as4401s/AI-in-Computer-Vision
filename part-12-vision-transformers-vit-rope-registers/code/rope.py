"""Rotary position embedding (RoPE) in two directions: we do not add a number to a token, we turn it.

What it does : 1. turns two numbers by hand, and shows that only the distance between two seats counts
               2. calculates the angles for the rows and for the columns of a picture, square or wide
               3. turns queries and keys, and moves the whole picture: the scores stay the same
What it needs: torch
Run          : python code/rope.py
"""
import math

import torch


def angles(rows, cols, size, base=100.0):
    """One angle for every pair of numbers: the first half from the row, the second half from the column."""
    speed = base ** (-torch.arange(0, size // 4) / (size // 4))
    r, c = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
    by_row = r.flatten()[:, None] * speed
    by_col = c.flatten()[:, None] * speed
    return torch.cat([by_row, by_col], dim=1)


def turn(x, a):
    """Turn every pair of numbers (x, y) by its own angle."""
    x, y = x[..., 0::2], x[..., 1::2]
    new_x = x * a.cos() - y * a.sin()
    new_y = x * a.sin() + y * a.cos()
    return torch.stack([new_x, new_y], dim=-1).flatten(-2)


if __name__ == "__main__":
    # 1. By hand: the same content (1, 0) on different seats, 30 degrees for every seat
    for one, two in ((1, 3), (4, 6), (2, 11)):
        speed = math.radians(30 if two < 11 else 10)
        a, b = [turn(torch.tensor([1.0, 0.0]), torch.tensor([seat * speed])) for seat in (one, two)]
        print(f"seat {one} and seat {two:2d}: turned by {math.degrees(one * speed):4.0f} and {math.degrees(two * speed):4.0f} degrees, score {a @ b:.2f}")

    # 2. The angles of a picture, one head with 64 numbers
    for rows, cols in ((14, 14), (10, 20), (14, 28)):
        print(f"{rows * 16} x {cols * 16} pixels: {rows} rows, {cols} columns, angles {tuple(angles(rows, cols, 64).shape)}")

    # 3. Move the whole picture by 5 rows and 3 columns: nothing changes for the scores
    torch.manual_seed(0)
    q, k = torch.randn(2, 14 * 14, 64)
    a = angles(14, 14, 64)
    big = angles(19, 17, 64).view(19, 17, -1)[5:, 3:].flatten(0, 1)     # the same seats, 5 rows and 3 columns further
    here = turn(q, a) @ turn(k, a).T
    there = turn(q, big) @ turn(k, big).T
    print(f"queries {tuple(q.shape)} -> turned {tuple(turn(q, a).shape)}")
    print(f"picture moved by 5 rows and 3 columns, largest change of a score: {(here - there).abs().max():.6f}")
    print(f"length of a token before {q[0].norm():.3f} and after the turn {turn(q, a)[0].norm():.3f}")
