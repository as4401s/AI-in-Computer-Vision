"""Every small number that video 10 calculates by hand.

What it needs: numpy. Run: python code/worked_examples.py
"""
import numpy as np

# 1. The stamp: a 3 x 3 filter for a vertical edge, dark on the left and bright on the right
patch = np.array([[0, 0, 9], [0, 0, 9], [0, 0, 9]])
edge = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]])
print("edge under the filter:", (patch * edge).sum(), "  flat wall under the filter:", (np.full((3, 3), 9) * edge).sum())


def slide(x, w):
    """Presses the filter w on every place of the picture x: multiply, add, and write one number."""
    k, n, m = len(w), x.shape[0] - len(w) + 1, x.shape[1] - len(w) + 1
    return np.array([[(x[i: i + k, j: j + k] * w).sum() for j in range(m)] for i in range(n)])


picture = np.array([[0, 0, 0, 9, 9, 9]] * 5)
print("picture 5 x 6, feature map:\n", slide(picture, edge))

# 2. Weights: a convolution against a layer where everything is connected
print("32 filters of 3 x 3 for 3 colours:", (3 * 3 * 3 + 1) * 32)
print("a full layer for the same sizes  :", f"{(32 * 32 * 3 + 1) * 32 * 32 * 32:,}")
print("photo 224 x 224 x 3 into 1,000 neurons:", f"{224 * 224 * 3 * 1000:,}")


# 3. The size of a feature map
def size(n, k, p, s):
    """n pixels, filter k, padding p, stride s"""
    return (n + 2 * p - k) // s + 1


print("32 pixels, filter 3, no padding  :", size(32, 3, 0, 1))
print("32 pixels, filter 3, padding 1   :", size(32, 3, 1, 1))
print("224 pixels, filter 7, padding 3, stride 2:", size(224, 7, 3, 2))
print("exercise: 64 pixels, filter 5, padding 2 :", size(64, 5, 2, 1), " then pooling:", size(64, 5, 2, 1) // 2)

# 4. Max pooling
v = np.array([[1, 3, 0, 2], [5, 2, 1, 0], [0, 1, 4, 4], [2, 0, 3, 8]])
print("max pooling:", v.reshape(2, 2, 2, 2).max(axis=(1, 3)).tolist())

# 5. The receptive field of our small network: three times convolution 3 x 3, pooling 2 x 2
field, jump, steps = 1, 1, []
for _ in range(3):
    field += (3 - 1) * jump
    steps.append(field)
    field += (2 - 1) * jump
    jump *= 2
    steps.append(field)
print("receptive field after every layer:", steps)

# 6. Weights of the small network
parts = [(3 * 9 + 1) * 32, (32 * 9 + 1) * 64, (64 * 9 + 1) * 128, 128 * 4 * 4 * 10 + 10]
print("small network:", parts, "together", f"{sum(parts):,}")

# 7. LeNet-5 and the head of AlexNet
le = [(1 * 25 + 1) * 6, (6 * 25 + 1) * 16, (16 * 25 + 1) * 120, 120 * 84 + 84, 84 * 10 + 10]
print("LeNet-5:", le, "together", f"{sum(le):,}")
head = [(256 * 6 * 6 + 1) * 4096, (4096 + 1) * 4096, (4096 + 1) * 1000]
print("the three full layers of AlexNet:", [f"{h:,}" for h in head], "together", f"{sum(head):,}", f"= {100 * sum(head) / 61_100_840:.0f} % of 61,100,840")

# 8. Three small filters instead of a large one (VGG), for c = 64 channels
c = 64
print("one 7 x 7:", f"{49 * c * c:,}", "  three 3 x 3:", f"{27 * c * c:,}")

# 9. The slope through ten blocks, if every block has a slope of 0.1
print("without skip connection:", f"{0.1 ** 10:.10f}", "  with skip connection:", round(1.1 ** 10, 2))
