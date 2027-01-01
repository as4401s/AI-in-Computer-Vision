"""
Every small number that video 52 calculates by hand.

What it needs: numpy.
Run:           python worked_examples.py
"""
import numpy as np


def title(s):
    print("\n" + s + "\n" + "-" * len(s))


title("Why a gimbal? how far the picture jumps = height x tan(angle)")
for degrees in (1, .01):
    print(f"50 metres high, turned by {degrees} degrees: {100 * 50 * np.tan(np.radians(degrees)):.1f} cm")

title("The chip alone: a mistake of 0.1 metres per second squared")
for t in (1, 10):
    print(f"after {t} seconds: 1/2 x 0.1 x {t} x {t} = {.5 * .1 * t * t:.2f} metres")

title("The state of visual-inertial odometry")
print("turned 3 + place 3 + speed 3 + mistakes of the chip 3 + 3 =", 3 + 3 + 3 + 3 + 3, "numbers")
print("the last 24 pictures, 6 numbers each =", 24 * 6, "more")

title("How far until I stand still? way = v x t + v x v / (2 x a)")
for v in (10, 20):
    print(f"{v} metres per second, 0.1 seconds to notice, brake 5: {v * .1:.0f} + {v * v / (2 * 5):.0f} = {v * .1 + v * v / 10:.0f} metres")

title("How big is one pixel on the ground? height x pixel / focal length")
g = 100 * 1.26e-6 / 4.5e-3
print(f"100 m x 1.26 micrometres / 4.5 millimetres = {100 * g:.1f} cm")
print(f"a car of 4.5 metres: {4.5 / g:.0f} pixels. Shoulders of 50 cm: {.5 / g:.0f} pixels")
print(f"the whole map of 8,832 pixels made 960 small: the car has {4.5 / .03125 * 960 / 8832:.0f} pixels left")

title("How many tiles? (without overlap)")
print("4,000 / 1,000 =", 4000 // 1000, "  3,000 / 1,000 =", 3000 // 1000, "  tiles:", 4 * 3)

title("How wide is a parking space on our map?")
print(f"41.3 metres / 15 = {41.3 / 15:.2f} metres.   9 feet = {9 * .3048:.2f} metres")

title("How close to the blade? distance = pixel x focal length / pixel on the chip")
print(f"three pixels on a crack of 1 mm: one pixel = {1 / 3:.2f} mm")
print(f"{1 / 3:.2f} mm x 50 mm / 4.4 micrometres = {(1e-3 / 3) * .05 / 4.4e-6:.1f} metres")

title("NDVI = (near infrared - red) / (near infrared + red)")
for name, n, r in (("healthy leaf", 50, 5), ("bare ground", 30, 25), ("question 2", 40, 10)):
    print(f"{name}: ({n} - {r}) / ({n} + {r}) = {(n - r) / (n + r):.2f}     with a cloud: ({n / 2} - {r / 2}) / ({n / 2} + {r / 2}) = {(n - r) / (n + r):.2f}")

title("How long does the battery last? energy / power")
for name, extra in (("the drone alone", 0), ("with a small computer", 15), ("with a big computer", 60)):
    print(f"{name}: 75 Wh / {150 + extra} W = {75 / (150 + extra) * 60:.1f} minutes")
