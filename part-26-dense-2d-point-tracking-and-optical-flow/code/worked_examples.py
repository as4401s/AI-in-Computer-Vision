"""Every small number that video 26 calculates by hand.

What it needs:   numpy
What to expect:  nine short examples. No film, no network
"""
import numpy as np

print("1. The brightness rule, in one row of pixels")
old, new = np.array([10, 20, 30, 40, 50]), np.array([0, 10, 20, 30, 40])
slope, change = old[3] - old[2], new[2] - old[2]
print(f"   at one place: before {old[2]}, now {new[2]}: change {change}. The slope to the right is {slope} per pixel")
print(f"   movement = - change / slope = {-change} / {slope} = {-change / slope:.0f} pixel to the right")

print("\n2. The aperture problem: one long edge, seen through a small hole")
for move in ((3, 0), (3, 4), (3, -2)):
    edge = lambda x, y: np.where(x - move[0] > 0, 1, 0)
    print(f"   the edge moves by {move}: the picture in the hole shows a shift of {move[0]} to the right")

print("\n3. Lucas-Kanade: many pixels vote")
Ix, Iy, It = np.array([10., 0, 10]), np.array([0., 10, 10]), np.array([-20., -10, -30])
A = np.array([[(Ix * Ix).sum(), (Ix * Iy).sum()], [(Ix * Iy).sum(), (Iy * Iy).sum()]])
b = -np.array([(Ix * It).sum(), (Iy * It).sum()])
print("   pixel 1 (slope to the right 10, change -20): 10 u = 20          pixel 2 (slope down 10, change -10): 10 v = 10")
print("   pixel 3 (both slopes 10, change -30):        10 u + 10 v = 30")
print(f"   the best answer for all three: u = {np.linalg.solve(A, b)[0]:.0f}, v = {np.linalg.solve(A, b)[1]:.0f}")

print("\n4. The pyramid: a large movement becomes small")
print("   " + ", ".join(f"1/{2 ** k}: {32 / 2 ** k:.0f} pixels" for k in range(6)))

print("\n5. One place in the correlation volume: the same description gives a large number")
place = np.array([.6, .8, 0])
for name, other in (("same thing", [.6, .8, 0]), ("a similar one", [.8, .6, 0]), ("another thing", [0, 0, 1.])):
    print(f"   {name:14s} {place @ np.array(other):.2f}")

print("\n6. How large is the correlation volume of RAFT? One eighth of the size, every place with every place")
for w, h in ((960, 520), (1920, 1080)):
    n = (w // 8) * (h // 8)
    print(f"   {w} x {h}: {w // 8} x {h // 8} = {n:,} places, {n * n:,} pairs")

print("\n7. Pause and try: the slope is 8, the change is -24")
print(f"   movement = 24 / 8 = {24 / 8:.0f} pixels")

print("\n8. Drift: a small mistake in every picture")
print(f"   0.1 pixel in the same direction, 100 pictures: {.1 * 100:.0f} pixels")
print(f"   pause and try: 0.2 pixels in every picture, 50 pictures: {.2 * 50:.0f} pixels")

print("\n9. How much is hidden? A window of 16 pictures, a point is hidden for 5")
print(f"   16 - 5 = {16 - 5} pictures tell where it was before and where it is after")

print("\n10. Question two: 40 pixels, in a picture of one eighth of the size")
print(f"   40 / 8 = {40 / 8:.0f} pixels")
