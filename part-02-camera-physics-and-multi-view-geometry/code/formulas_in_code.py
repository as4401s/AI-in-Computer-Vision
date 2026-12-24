"""The formulas of Video 2 in code: every line that you see on the screen, with its output.

What it does : field of view, projection with K, the move and the turn of the camera, noise,
               gamma, and distance from two cameras
What it needs: NumPy
What to expect: the printed numbers are the numbers on the screen in the video
Run          : python code/formulas_in_code.py
"""
import numpy as np


def title(text):
    """Print a heading, so the output is easy to follow."""
    print(f"\n{text}\n" + "-" * len(text))


# ---------------------------------------------------------------- 1. field of view
title("1. Field of view = 2 arctan(w / 2f)")
for f in (1000, 4000):
    half = np.arctan(1920 / 2 / f)                             # the angle on one side, in radians
    print(f"f = {f}: {np.degrees(2 * half):.0f} degrees")

# ---------------------------------------------------------------- 2. projection
title("2. Projection:  u = f X / Z + cx,  v = f Y / Z + cy")
K = np.array([[1000, 0, 960],                                  # f, 0, middle from the left
              [0, 1000, 540],                                  # 0, f, middle from the top
              [0, 0, 1]])
cone = np.array([2, 1, 10])                                    # 2 m right, 1 m down, 10 m ahead

a, b, z = K @ cone                                             # one matrix multiplication
u, v = a / z, b / z                                            # divide by the distance
print(a, b, z)
print(u, v)

# ---------------------------------------------------------------- 3. the camera in the world
title("3. From the world to the camera:  R (P - C)  =  R P + t")
R = np.array([[0, -1, 0],                                      # right of the camera is south
              [0, 0, -1],                                      # down is the opposite of up
              [1, 0, 0]])                                      # ahead is east
C = np.array([1, 2, 0])                                        # the camera: 1 m east, 2 m north
P = np.array([5, 3, 0])                                        # the parcel: 5 m east, 3 m north

print(R @ (P - C))                                             # first move, then turn
t = -R @ C
print(t)
print(R @ P + t)                                               # the same point

# ---------------------------------------------------------------- 4. noise
title("4. Noise = square root of the number of photons")
rng = np.random.default_rng(1)
for n in (100, 400, 10_000):
    light = rng.poisson(n, 100_000)                            # 100,000 pixels look at the same grey wall
    print(f"{n:6d} photons: +/- {light.std():5.1f}  = {light.std() / n:.0%}")

# ---------------------------------------------------------------- 5. gamma
title("5. Gamma:  s = 1.055 L^(1 / 2.4) - 0.055")


def gamma(light):
    """Light from 0 to 1 becomes a stored number from 0 to 255."""
    return 255 * (1.055 * light ** (1 / 2.4) - 0.055)


def back(stored):
    """The other direction: from the stored number to the light."""
    return ((stored / 255 + 0.055) / 1.055) ** 2.4


print(f"{gamma(0.18):.0f}")
print(f"{back(118):.2f}")
print(f"{back(236):.2f}")
print(f"{back(236) / back(118):.1f}")

# ---------------------------------------------------------------- 6. distance from two cameras
title("6. Stereo:  Z = f B / d")
f, B = 1000, 0.5                                               # pixels, metres
for d in (100, 25):
    Z = f * B / d
    wrong = f * B / (d - 1)                                    # what if the jump is one pixel too small?
    print(f"jump {d}: {Z:.1f} m, one pixel wrong: {wrong:.1f} m")
