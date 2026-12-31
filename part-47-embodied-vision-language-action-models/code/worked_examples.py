"""Every small number that the video calculates by hand (decisions, action tokens, flow matching).

What it needs:   numpy
How to run it:   python worked_examples.py
"""
import numpy as np


def title(s):
    print("\n" + s + "\n" + "-" * len(s))


title("Why fewer decisions help: every decision is right 99 times out of 100")
print("400 decisions, all right: 0.99 ^ 400 =", round(.99 ** 400, 3))
print("  4 decisions, all right: 0.99 ^   4 =", round(.99 ** 4, 3))
print("pause and try, 300 steps in chunks of 50:", 300 // 50, "decisions")
print("question 1, 200 steps in chunks of 40:", 200 // 40, "decisions")

title("ACT: how many tokens?")
print("a picture of 480 x 640, and one token for every 32 x 32 pixels:", 480 // 32, "x", 640 // 32, "=", (480 // 32) * (640 // 32))
print("+ 1 token for the joints + 1 token for the style =", 15 * 20 + 2)

title("Overlapping plans: the average of three plans for the same moment")
print("(5.0 + 5.2 + 5.4) / 3 =", round((5.0 + 5.2 + 5.4) / 3, 2), "cm")

title("OpenVLA: a movement becomes a token (256 pieces from -10 to +10 cm)")
LOW, HIGH, N = -10.0, 10.0, 256


def to_token(v):
    return int(np.clip((v - LOW) / (HIGH - LOW) * N, 0, N - 1))


def to_movement(token):
    return LOW + (token + 0.5) * (HIGH - LOW) / N              # the middle of the piece


print("one piece is 20 cm / 256 =", round(20 / 256 * 10, 2), "mm wide")
print("3 cm: (3 + 10) / 20 =", 13 / 20, "  x 256 =", 13 / 20 * 256, "  token", to_token(3.0), "  and back:", round(to_movement(to_token(3.0)), 2), "cm")
print("pause and try, no movement: token", to_token(0.0))

title("pi-zero: flow matching for one number")
A, noise, tau = 6.0, -2.0, 0.25
mix = tau * A + (1 - tau) * noise
print("the plan A = 6, the noise = -2, tau = 0.25:  0.25 x 6 + 0.75 x (-2) =", mix)
print("the right direction A - noise =", A - noise, "  our network says 7, so the loss is", (7 - (A - noise)) ** 2)
x, way = noise, [noise]
for _ in range(10):                                            # ten small steps, and each one goes a tenth of the way
    x += 0.1 * (A - noise)
    way.append(round(x, 1))
print("ten steps:", way)
print("question 2, the plan 4 and the noise 1: direction", 4 - 1)
