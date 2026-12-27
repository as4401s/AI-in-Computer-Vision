"""Every small number that video 18 calculates by hand. Needs only NumPy.

What to expect: the seating plan of the party, the cost of one answer, and how much work deformable attention saves
"""
from itertools import permutations
from math import factorial
import numpy as np

print("--- The party: how many metres does every guest walk to every chair?")
walk = np.array([[1, 2, 6],                                   # guest A to chair 1, 2, 3
                 [2, 6, 7],                                   # guest B
                 [5, 4, 3]])                                  # guest C
print(walk)
left, chairs, total = [0, 1, 2], [0, 1, 2], 0
while left:                                                   # the simple way: always the shortest walk first
    g, c = min(((g, c) for g in left for c in chairs), key=lambda q: walk[q])
    print(f"shortest walk first: guest {'ABC'[g]} takes chair {c + 1}, {walk[g, c]} m")
    total += walk[g, c]
    left.remove(g)
    chairs.remove(c)
print("together:", total, "m")
for plan in permutations(range(3)):
    print("plan", " ".join(f"{'ABC'[g]}{c + 1}" for g, c in enumerate(plan)), "=", sum(walk[g, c] for g, c in enumerate(plan)), "m")
print(f"plans for 3 guests: {factorial(3)}, for 10 guests: {factorial(10):,}")

print("\n--- The Hungarian algorithm on this table")
step = walk - walk.min(1, keepdims=True)
print("take the smallest number away in every row", walk.min(1), "\n", step)
column = step.min(0)
step = step - column
print("and in every column", column, "\n", step)
print("zeros: A2, B1, C3 ->", walk[0, 1], "+", walk[1, 0], "+", walk[2, 2], "=", walk[0, 1] + walk[1, 0] + walk[2, 2], "m")

print("\n--- Pause and try: two guests, two chairs")
two = np.array([[1, 2], [3, 9]])
print("A1 B2 =", two[0, 0] + two[1, 1], "m    A2 B1 =", two[0, 1] + two[1, 0], "m")

print("\n--- From a photo to tokens (street, 800 x 1196 pixels)")
rows, cols = int(np.ceil(800 / 32)), int(np.ceil(1196 / 32))
print(f"{rows} x {cols} = {rows * cols} tokens")

print("\n--- Attention everywhere, or at a few points?")
maps = [(100, 150), (50, 75), (25, 38), (13, 19)]             # the four maps of Deformable DETR for our street
places = sum(h * w for h, w in maps)
points = 8 * 4 * 4
print(f"places on four maps: {places:,}, pairs: {places ** 2:,}")
print(f"deformable: 8 heads x 4 points x 4 maps = {points} looks per place, together {places * points:,}: {places / points:.0f} times less")

print("\n--- RT-DETR: attention only on the coarse map")
print(f"{80 * 80:,} + {40 * 40:,} + {20 * 20} = {80 * 80 + 40 * 40 + 20 * 20:,} places, but only {20 * 20} of them talk to each other")

print("\n--- RF-DETR Nano: 384 x 384 pixels in patches of 16 x 16")
n = 384 // 16
print(f"{n} x {n} = {n * n} tokens, in 4 windows of {n * n // 4}")
print(f"pixels compared with DETR: {800 * 1196 / 384 ** 2:.1f} times fewer")

print("\n--- Training rounds (epochs)")
print(f"DETR 500, Deformable DETR 50, DINO 12: {500 / 12:.0f} times fewer")
