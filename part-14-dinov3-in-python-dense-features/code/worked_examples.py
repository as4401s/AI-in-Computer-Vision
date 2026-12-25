"""Every small number that the video calculates by hand.

What it does : PCA with four patches, the weights of a small Vision Transformer, cosine similarity, close enough (PCK),
               a linear probe, an attentive probe, and the distance from a logarithm
What it needs: numpy
Run          : python code/worked_examples.py
"""
import numpy as np

# 1. PCA by hand: four patches with two numbers each, one direction of length one
names, x = ["sky", "grass", "leg", "ear"], np.array([[1, 1], [5, 4], [13, 10], [17, 13]], float)
mean, w = x.mean(0), np.array([0.8, 0.6])
print("average of the four patches:", mean, "  length of the direction:", np.linalg.norm(w).round(2))
for n, v in zip(names, x):
    print(f"  {n:<6}{v - mean} . {w} = {(v - mean) @ w:5.1f}")
print("the best direction, found by numpy:", np.abs(np.linalg.svd(x - mean)[2][0]).round(2))
print("pause and try: [13 10] gives", ((np.array([13, 10]) - mean) @ w).round(1))

# 2. How many weights are in DINOv3 ViT-S/16?
d = 384
first = 16 * 16 * 3 * d + d
attention = 3 * d * d + d * d + d                      # question, key and value, and the way out. RoPE has no weights
think = (d * 4 * d + 4 * d) + (4 * d * d + d)          # four times wider, and back
small = 2 * 2 * d + 2 * d                              # two layer norms, two layer scales
block = attention + think + small
print(f"\nfirst layer: 16 * 16 * 3 * {d} + {d} = {first:,}")
print(f"one block: {block:,}   twelve blocks: {12 * block:,}   together: {(first + 12 * block) / 1e6:.1f} million")
print(f"512 pixels, patches of 16: {(512 // 16) ** 2:,} patches + 1 class token + 4 registers = {(512 // 16) ** 2 + 5:,} tokens")
print(f"518 pixels, patches of 14: {(518 // 14) ** 2:,} patches + 1 class token + 4 registers = {(518 // 14) ** 2 + 5:,} tokens")
print(f"four layers together: 4 * {d} = {4 * d:,} numbers per patch")


# 3. Cosine similarity
def cosine(a, b):
    """Multiply, add, and divide by both lengths."""
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))


ear = np.array([3.0, 4.0])
print()
for n, v in (("ear of the horse", [4, 3]), ("belly", [5, 0]), ("grass", [4, -3])):
    print(f"ear of the dog and {n:<17}: {cosine(ear, np.array(v, float)):.2f}")
print(f"pause and try: patch 1 {cosine(ear, np.array([0.0, 5.0])):.2f}   patch 2 {cosine(ear, np.array([5.0, 0.0])):.2f}")

# 4. Close enough: PCK at 0.1
size, found = 300, np.array([12, 45])
print(f"\na person of {size} pixels: close enough is less than {0.1 * size:.0f} pixels.", dict(zip(found.tolist(), (found < 0.1 * size).tolist())))

# 5. A linear probe with three numbers and two answers
token, weights = np.array([2, -1, 3]), np.array([[1, 0, 2], [0, 3, 1]])
print("scores for ill and healthy:", weights @ token)
print(f"weights of our leaf probe: 3 * {d} + 3 = {3 * d + 3:,}")

# 6. An attentive probe: softmax makes shares, then a weighted average
score, value = np.array([2.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0])
share = np.exp(score) / np.exp(score).sum()
print("shares:", share.round(2), f"  simple average {value.mean():.1f}   weighted average {share @ value:.1f}")

# 7. The distance from a logarithm
print(f"e^0.7 = {np.exp(0.7):.1f} metres")
