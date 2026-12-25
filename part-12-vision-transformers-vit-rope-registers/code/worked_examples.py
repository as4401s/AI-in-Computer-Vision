"""Every small number that video 12 calculates by hand.

What it needs: numpy. Run: python code/worked_examples.py
"""
import math

import numpy as np

# 1. From a photo to tokens
side, patch = 224, 16
n = (side // patch) ** 2
print(f"{side} / {patch} = {side // patch} patches in a row, {side // patch} * {side // patch} = {n} patches, with the class token {n + 1}")
print(f"numbers in one patch: {patch} * {patch} * 3 = {patch * patch * 3}")
small = (side // 8) ** 2
print(f"patches of 8 x 8 pixels: {small} patches ({small // n} times as many), {small ** 2 // n ** 2} times as many pairs")

# 2. Pause and try: 320 x 320 pixels
print(f"320 x 320 pixels: {(320 // 16) ** 2} patches, with the class token {(320 // 16) ** 2 + 1}")

# 3. Attention by hand: one query, and the keys of the ear, the eye and the ground
query = np.array([2.0, 0.0])
keys = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
scores = keys @ query
smaller = scores / math.sqrt(len(query))
shares = np.exp(smaller) / np.exp(smaller).sum()
print("scores:", scores, "  divided by the root of 2:", np.round(smaller, 2), "  shares:", [f"{100 * s:.0f} %" for s in shares])

# 4. RoPE by hand: the same content, 30 degrees for every seat
content = np.array([1.0, 0.0])


def turn(v, degrees):
    """Turn a pair of numbers: new x = x cos - y sin, new y = x sin + y cos."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([v[0] * c - v[1] * s, v[0] * s + v[1] * c])


for a, b in ((1, 3), (4, 6)):
    print(f"seat {a} and seat {b}: turned by {30 * a} and {30 * b} degrees, score {turn(content, 30 * a) @ turn(content, 30 * b):.2f}")
print(f"pause and try: 10 degrees for every seat, seat 2 and seat 11: {10 * (11 - 2)} degrees, after 5 seats more: {10 * (16 - 7)} degrees")

# 5. The price of attention
for side in (224, 1792):
    n = (side // 16) ** 2
    print(f"{side} x {side} pixels: {n:,} patches, a table with {n * n:,} numbers, {n * n * 4 / 1e6:.1f} MB for one head (4 bytes for every number)")

# 6. Softmax in tiles: only two notes, the sum so far and the numbers that belong to it
total = 0
for tile in ([2, 1], [5]):
    total += sum(tile)
    print(f"tile {tile}: the sum so far is {total}")
print("shares at the end:", [f"{v}/{total}" for v in (2, 1, 5)], "=", [f"{100 * v / total:.1f} %" for v in (2, 1, 5)])

# 7. How long is a list of numbers?
print(f"length of (3, 4): root of {3 * 3} + {4 * 4} = root of {3 * 3 + 4 * 4} = {np.linalg.norm([3, 4]):.0f}")

# 8. What do four registers cost?
print(f"four registers: 4 * 768 = {4 * 768:,} weights, {100 * 4 * 768 / 86_567_656:.4f} % of ViT-B/16")

# 9. The quiz: 224 x 448 pixels
print(f"224 x 448 pixels: {224 // 16} rows, {448 // 16} columns, {224 // 16 * (448 // 16)} patches")
