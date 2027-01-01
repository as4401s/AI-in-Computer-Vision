"""
Every small number that Video 54 calculates by hand. Needs only NumPy.

Run:  python worked_examples.py
"""
import numpy as np

print("1. Latency: how far do we fly blind?")
print("   drone: 10 metres per second x 0.1 seconds =", 10 * .1, "metre")
print("   car:   36 metres per second x 0.1 seconds =", round(36 * .1, 1), "metres")
print("   quiz:   5 metres per second x 0.2 seconds =", 5 * .2, "metre")

print("\n2. How much work is in our car finder?   (one picture, 640 x 640)")
# (numbers in, numbers out, size of the picture that comes out). Every convolution looks at 3 x 3 places
c, side = 16, 640
plan = [(3, c, 2), (c, c, 2), (c, 2 * c, 4), (2 * c, 2 * c, 4), (2 * c, 4 * c, 8), (4 * c, 4 * c, 8), (4 * c, 6 * c, 16), (6 * c, 6 * c, 16),
        (6 * c, 8 * c, 32), (8 * c, 8 * c, 32), (14 * c, 6 * c, 16), (10 * c, 4 * c, 8), (6 * c, 3 * c, 4)]
work = [i * o * 9 * (side // s) ** 2 for i, o, s in plan] + [3 * c * 5 * (side // 4) ** 2]
print(f"   {len(work)} convolutions, {sum(work) / 1e9:.2f} billion multiplications. The biggest one alone: {max(work) / sum(work):.0%}")

print("\n3. Layer fusion: batch norm disappears in the convolution")
w, b, mean, spread, gain, move = .5, 1., 3., 2., 4., 0.
x = 6.
two = gain * ((w * x + b) - mean) / spread + move
W, B = gain * w / spread, gain * (b - mean) / spread + move
print(f"   two steps: {w} x {x:g} + {b:g} = {w * x + b:g}, then ({w * x + b:g} - {mean:g}) / {spread:g} x {gain:g} = {two:g}")
print(f"   new numbers: {W:g} and {B:g}.  One step: {W:g} x {x:g} {B:+g} = {W * x + B:g}")

print("\n4. Quantisation: a ruler with 256 lines")
step = 5.1 / 255
print(f"   step = 5.1 / 255 = {step:.2f}")
q = round(1.37 / step + 1e-9)
print(f"   1.37 / {step:.2f} = {1.37 / step:.1f} -> we store {int(np.floor(1.37 / step + .5))}, and we get back {int(np.floor(1.37 / step + .5)) * step:.2f}")
print(f"   7 / {step:.2f} = {7 / step:.0f} -> we store {min(255, round(7 / step))}, and we get back {min(255, round(7 / step)) * step:.1f}")

print("\n5. A quantised convolution, only whole numbers")
values, weights, fixed = np.array([52, 200, 17, 96]), np.array([33, -12, 105, 7]), .0132
print("   products", (values * weights).tolist(), "sum", int((values * weights).sum()), "x", fixed, "=", round(float((values * weights).sum() * fixed), 1), "->", int(round((values * weights).sum() * fixed)))

print("\n6. How much smaller?   32 bits / 8 bits =", 32 // 8, "times")
