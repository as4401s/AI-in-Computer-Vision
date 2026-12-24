"""Every small number that the video calculates by hand.

What it does : repeats the examples about corners, SIFT, binary descriptors, the ratio test, RANSAC, HOG, and the cascade
What it needs: numpy
What to expect: the same numbers as in the video
Run          : python code/worked_examples.py
"""
import numpy as np

# --- Corners: three small matrices M, with k = 0.05 ----------------------------------------------------------------------------
for name, M in (("flat", [[0, 0], [0, 0]]), ("edge", [[10, 0], [0, 0]]), ("corner", [[10, 0], [0, 8]])):
    M = np.array(M, float)
    det, trace = np.linalg.det(M), np.trace(M)
    print(f"{name:7s} det {det:.0f}  trace {trace:.0f}  Harris {det - 0.05 * trace ** 2:.1f}  smaller eigenvalue {min(np.linalg.eigvalsh(M)):.0f}")

# --- The move of a window: sum of the squared differences --------------------------------------------------------------------------
before, after = np.array([10, 10, 80, 80]), np.array([10, 80, 80, 80])
print("differences:", (after - before).tolist(), " squared and added:", int(((after - before) ** 2).sum()))

# --- SIFT: 26 neighbours, 128 numbers, and light that does not matter ------------------------------------------------------------------
print("neighbours:", 8 + 9 + 9, " numbers:", 4 * 4 * 8)
v = np.array([3.0, 4.0])
print("length", np.linalg.norm(v), "->", v / np.linalg.norm(v), "  twice as bright:", (2 * v) / np.linalg.norm(2 * v))

# --- Binary descriptors: count the different bits ---------------------------------------------------------------------------------------
a, b = 0b10110010, 0b10010110
print("different bits:", f"{a ^ b:08b}", "->", bin(a ^ b).count("1"))
print("bytes per descriptor: SIFT", 128 * 4, " ORB", 256 // 8)

# --- The ratio test ------------------------------------------------------------------------------------------------------------------------
for best, second in ((30, 80), (60, 63)):
    print(f"{best} / {second} = {best / second:.2f}  {'keep' if best / second < 0.75 else 'throw away'}")

# --- RANSAC: how many tries do we need for a 99 % chance? --------------------------------------------------------------------------------------
for w in (0.5, 0.75):
    print(f"{w:.0%} good pairs: all four good {w ** 4:.4f}  tries {np.ceil(np.log(1 - 0.99) / np.log(1 - w ** 4)):.0f}")

# --- HOG: one pixel votes, and the length of the whole descriptor ----------------------------------------------------------------------------------
angle, strength = 35, 8
print(f"angle {angle}: bin 20-40 centre 30 gets {strength * (1 - (angle - 30) / 20):.0f}, the next one gets {strength * (angle - 30) / 20:.0f}")
print("HOG numbers:", 7 * 15, "blocks x 4 cells x 9 directions =", 7 * 15 * 4 * 9)
print("score:", 0.5 * 2 + (-1.0) * 0.5 + 2.0 * 1 - 1.5)

# --- Integral image: the sum of a rectangle from four numbers -------------------------------------------------------------------------------------------
P = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
S = P.cumsum(0).cumsum(1)
print("integral image:", S.tolist())
print("sum of the lower right 2 x 2:", int(S[2, 2] - S[0, 2] - S[2, 0] + S[0, 0]))

# --- Cascade: ten stages in a row ----------------------------------------------------------------------------------------------------------------------------
print(f"ten stages: faces kept {0.99 ** 10:.2f}, other windows left {0.5 ** 10:.4f}")
