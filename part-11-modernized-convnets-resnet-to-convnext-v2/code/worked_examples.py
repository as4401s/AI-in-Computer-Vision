"""Every small number that video 11 calculates by hand.

What it needs: numpy. Run: python code/worked_examples.py
"""
import math

import numpy as np

# 1. Attention against convolution, when the picture gets larger (patches of 16 x 16 pixels)
for side in (224, 896):
    n = (side // 16) ** 2
    print(f"{side} x {side} pixels: {n:,} patches, {n * n:,} pairs for attention, {n * 49:,} looks for a 7 x 7 window")
print("4 times as wide and high:", (896 // 224) ** 2, "times the convolution work,", (896 // 224) ** 4, "times the attention work")

# 2. One normal convolution against the depthwise separable way: 3 x 3 pixels, 128 maps in, 128 maps out, no bias
k, c, d = 3, 128, 128
normal, alone, meeting = k * k * c * d, k * k * c, c * d
print(f"normal: {k} * {k} * {c} * {d} = {normal:,}")
print(f"every channel alone: {k} * {k} * {c} = {alone:,}   the meeting (1 x 1): {c} * {d} = {meeting:,}   together {alone + meeting:,}")
print(f"{normal / (alone + meeting):.1f} times fewer;  1/d + 1/k^2 = {1 / d + 1 / k ** 2:.3f} = {(alone + meeting) / normal:.3f}")

# 3. ResNet bottleneck: 256 -> 64 -> 64 -> 256, against two normal 3 x 3 convolutions with 256 maps
narrow = 256 * 64 + 9 * 64 * 64 + 64 * 256
print(f"bottleneck: {256 * 64:,} + {9 * 64 * 64:,} + {64 * 256:,} = {narrow:,}   two normal ones: {2 * 9 * 256 * 256:,}   ({2 * 9 * 256 * 256 / narrow:.0f} times more)")

# 4. MobileNet block: 24 -> 144 -> 144 -> 24
print(f"inverted residual: {24 * 144:,} + {9 * 144:,} + {144 * 24:,} = {24 * 144 + 9 * 144 + 144 * 24:,}")

# 5. Pause and try: 3 x 3 pixels, 64 maps in, 64 maps out
print(f"64 maps: normal {9 * 64 * 64:,}   depthwise {9 * 64:,} + {64 * 64:,} = {9 * 64 + 64 * 64:,}")

# 6. A large window is cheap if every channel works alone (96 maps)
print(f"96 maps: normal 7 x 7 {49 * 96 * 96:,}   depthwise 7 x 7 {49 * 96:,}   depthwise 3 x 3 {9 * 96:,}")

# 7. Layer normalisation of three numbers, and GELU next to ReLU
x = np.array([2.0, 4.0, 6.0])
print("layer norm of 2, 4, 6: mean", x.mean(), " spread", round(x.std(), 2), " result", np.round((x - x.mean()) / x.std(), 2))
gelu = lambda v: v * 0.5 * (1 + math.erf(v / math.sqrt(2)))
print("GELU of -2, -1, 0, 1, 2:", [round(gelu(v), 2) for v in (-2, -1, 0, 1, 2)])

# 8. The ConvNeXt-V2 block with 96 channels
parts = dict(depthwise=49 * 96 + 96, layer_norm=2 * 96, wide=96 * 384 + 384, grn=2 * 384, narrow=384 * 96 + 96)
print("ConvNeXt-V2 block:", " + ".join(f"{v:,}" for v in parts.values()), "=", f"{sum(parts.values()):,}")

# 9. GRN by hand: three channels with 2 x 2 places
maps = np.array([[[3.0, 0.0], [0.0, 4.0]], [[1.0, 1.0], [1.0, 1.0]], [[0.0, 2.0], [0.0, 0.0]]])
strength = np.sqrt((maps ** 2).sum(axis=(1, 2)))
share = strength / strength.mean()
print("GRN step 1, strength:", strength, "  mean", strength.mean())
print("GRN step 2, share   :", np.round(share, 2))
print("GRN step 3, the 4 of the first map becomes", round(float(maps[0, 1, 1] * share[0]), 2), "  the 2 of the third map becomes", round(float(maps[2, 0, 1] * share[2]), 2))

# 10. Quiz: strengths 8, 2 and 2
s = np.array([8.0, 2.0, 2.0])
print("quiz, GRN with strengths 8, 2, 2: shares", s / s.mean())
