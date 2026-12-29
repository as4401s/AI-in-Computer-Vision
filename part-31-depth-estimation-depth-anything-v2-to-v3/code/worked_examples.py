"""worked_examples.py : every small number that the video calculates by hand.

What it needs:   numpy
What to expect:  the same numbers as on the screen
"""
import numpy as np

print("1. A toy car and a real car")
focal = 1000                                      # the lens, in pixels
for name, length, distance in (("real car", 4.0, 20.0), ("toy car", 0.10, 0.5)):
    print(f"   {name}: {length} m long, {distance} m away -> {focal * length / distance:.0f} pixels wide")

print("2. Depth and disparity")
depth = np.array([1.0, 2.0, 5.0])                 # metres: a cup, a chair, a wall
disparity = 1 / depth
print("   depth:", depth, " disparity = 1 / depth:", disparity)

print("3. Two networks, two rulers")
first = np.array([9.0, 4.0, 1.0])                 # what network A says about the cup, the chair and the wall
second = 2 * first + 1                            # network B says 19, 9 and 3
for name, answer in (("network A", first), ("network B", second)):
    table = np.stack([answer, np.ones(3)], axis=1)
    s, t = np.linalg.lstsq(table, disparity, rcond=None)[0]
    print(f"   {name}: {answer} -> scale {s:.2f}, shift {t:.2f} -> disparity {np.round(s * answer + t, 2)}"
          f" -> depth {np.round(1 / (s * answer + t), 2)} m")

print("4. The loss after the best scale and shift")
aligned = np.array([1.0, 0.6, 0.2])               # the chair is wrong: 0.6 and not 0.5
print("   mean difference: %.3f" % np.abs(aligned - disparity).mean(), " half of it: %.3f" % (np.abs(aligned - disparity).mean() / 2))

print("5. The lens: the same answer, two lenses (Depth Anything 3, metric model)")
answer = 1.5
for f in (600, 1200):
    print(f"   focal length {f} pixels: {f} x {answer} / 300 = {f * answer / 300:.0f} metres")

print("6. One pixel goes back into the room")
u, f, z = 300, 900, 3.0
print(f"   {u} pixels right of the middle, focal length {f}, depth {z} m -> {u * z / f:.0f} metre to the right")

print("7. AbsRel and delta one")
true, guess = np.array([2.0, 4.0, 10.0]), np.array([2.2, 5.2, 10.0])
ratio = np.maximum(guess / true, true / guess)
print("   errors:", np.round(np.abs(guess - true) / true, 2), " AbsRel: %.3f" % np.mean(np.abs(guess - true) / true))
print("   ratios:", np.round(ratio, 2), " within 1.25: %d of 3" % (ratio < 1.25).sum())
