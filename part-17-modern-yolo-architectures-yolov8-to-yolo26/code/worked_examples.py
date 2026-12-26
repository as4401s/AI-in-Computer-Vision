"""Every small number that the video calculates by hand.

What it needs:   only NumPy
What to expect:  a few lines per topic, in less than one second
"""
import numpy as np

print("--- One convolution block: 3 channels in, 16 out, a window of 3 x 3")
weights = 3 * 16 * 3 * 3
norm = 2 * 16                                               # batch normalization: one scale and one shift per channel
print(f"3 x 16 x 3 x 3 = {weights}, plus 2 x 16 = {norm}, together {weights + norm}")

print("\n--- Two plain bottlenecks against the shared way (128 channels)")
conv = lambda a, b, k: a * b * k * k + 2 * b                # a convolution without bias, and its batch normalization
plain = 2 * 2 * conv(128, 128, 3)                           # two bottlenecks with two convolutions each
c2f = conv(128, 128, 1) + 2 * 2 * conv(64, 64, 3) + conv(4 * 64, 128, 1)
c3k2 = conv(128, 128, 1) + 2 * (conv(64, 32, 3) + conv(32, 64, 3)) + conv(4 * 64, 128, 1)
print(f"plain {plain:,d}   C2f {c2f:,d}   C3k2 {c3k2:,d}")
print(f"C2f has {plain / c2f:.1f} times fewer than plain, C3k2 has {1 - c3k2 / c2f:.0%} fewer than C2f")

print("\n--- How many places? (picture 640 x 640)")
places = [(640 // s) ** 2 for s in (8, 16, 32)]
print(" + ".join(f"{p:,d}" for p in places), f"= {sum(places):,d} places, times 84 numbers = {sum(places) * 84:,d}")
print("pause and try: 640 divided by 2, five times:", *[640 // 2 ** i for i in range(1, 6)], "-> 20 x 20 =", 20 * 20)

print("\n--- Four distances become a box")
cx, cy, stride = 216, 334, 16                               # the centre of one place, and its step in pixels
left, top, right, bottom = 2.27, 2.25, 2.38, 2.1           # what YOLO26 says for the black car
print(f"box: {cx - left * stride:.0f}, {cy - top * stride:.0f}, {cx + right * stride:.0f}, {cy + bottom * stride:.0f}")

print("\n--- Distribution focal loss: a side as 16 probabilities")
p = np.zeros(16)
p[2], p[3], p[4] = .2, .7, .1                               # the network votes for the distances 2, 3 and 4
expected = (p * np.arange(16)).sum()
print(f"expected value: 2 x 0.2 + 3 x 0.7 + 4 x 0.1 = {expected:.1f} steps, times 16 = {expected * 16:.0f} pixels")
truth = 2.8                                                 # the true edge is between 2 and 3
low = int(truth)
w_low, w_high = low + 1 - truth, truth - low                # the nearer neighbour gets more weight
loss = -(w_low * np.log(p[low]) + w_high * np.log(p[low + 1]))
print(f"weights {w_low:.1f} and {w_high:.1f}, loss = {w_low * -np.log(p[low]):.2f} + {w_high * -np.log(p[low + 1]):.2f} = {loss:.2f}")
print(f"longest distance with 16 bins at stride 32: 15 x 32 = {15 * 32} pixels")

print("\n--- Task-aligned assigner: score to the power of 0.5, times IoU to the power of 6")
t = lambda score, iou: score ** .5 * iou ** 6
print(f"place A: score 0.9, IoU 0.6 -> {.9 ** .5:.2f} x {.6 ** 6:.3f} = {t(.9, .6):.2f}")
print(f"place B: score 0.5, IoU 0.9 -> {.5 ** .5:.2f} x {.9 ** 6:.2f} = {t(.5, .9):.2f}")
print(f"pause and try: score 0.64, IoU 1.0 -> {t(.64, 1):.2f}    score 1.0, IoU 0.5 -> {t(1, .5):.3f}")

print("\n--- ProgLoss: how the weights of the two heads change (245 rounds)")
rounds = 245
for e in (0, 61, 122, 183, 244):
    many = max(1 - e / (rounds - 1), 0) * (.8 - .1) + .1
    print(f"round {e + 1:3d}: many answers {many:.2f}   one answer {1 - many:.2f}")

print("\n--- Small-target-aware assignment: a tiny object between the places")
centres = np.arange(80) * 8 + 4                             # the finest map: one place every 8 pixels
side = lambda a, b: int(((centres > a) & (centres < b)).sum())
x0, x1 = 101, 107                                           # an object that is 6 pixels wide
print(f"6 pixels wide: {side(x0, x1)} columns inside, so {side(x0, x1) ** 2} places")
mid = (x0 + x1) / 2
print(f"16 pixels wide: {side(mid - 8, mid + 8)} columns inside, so {side(mid - 8, mid + 8) ** 2} places")

print("\n--- Quality on COCO, YOLO26n, from the paper of June 2026")
print(f"many answers and clean-up 40.9, one answer 40.1: a difference of {40.9 - 40.1:.1f}")
