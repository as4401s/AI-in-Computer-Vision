"""Every small number that video 13 calculates by hand.

What it needs: numpy. Run: python code/worked_examples.py
"""
import numpy as np


def softmax(scores):
    """Positive shares that add up to one."""
    e = np.exp(np.asarray(scores, float))
    return e / e.sum()


def percent(shares):
    """Write shares as whole percent."""
    return "  ".join(f"{100 * s:.0f} %" for s in shares)


# 1. What do names cost? Five seconds for every photo
hours = 1_000_000 * 5 / 3600
print(f"1 million photos * 5 seconds = {hours:,.0f} hours = {hours / 8:.0f} days with 8 hours")
print(f"1.689 billion photos * 5 seconds = {1.689e9 * 5 / 3600 / 24 / 365:.0f} years without a break")

# 2. The contrastive loss: similarity with the partner, and with two strangers
similar = np.array([0.8, 0.2, 0.0])
temperature = 0.2
print("\ndivided by the temperature:", np.round(similar / temperature, 1), "  shares:", percent(softmax(similar / temperature)))
print("without dividing:          ", similar, "  shares:", percent(softmax(similar)))
for share in (1.0, softmax(similar / temperature)[0], softmax(similar)[0]):
    print(f"share of the partner {100 * share:3.0f} %: loss = -ln({share:.2f}) = {abs(np.log(share)):.2f}")

# 3. Strangers in one batch: every photo gives two pieces. Take away yourself and your partner
for batch in (4, 256, 8192):
    print(f"batch of {batch:5,} photos: {2 * batch:6,} pieces, {2 * batch - 2:6,} strangers")

# 4. A quarter of the patches stays visible
for side, patch in ((224, 16), (96, 8)):
    n = (side // patch) ** 2
    print(f"{side} x {side} pixels, patches of {patch} x {patch}: {n} patches, {n // 4} are visible, {n - n // 4} are hidden")

# 5. The loss of the masked autoencoder: one hidden patch with four pixels
real, painted = np.array([2, 4, 6, 8]), np.array([3, 4, 4, 8])
difference = painted - real
print("\ndifferences:", difference, "  squared:", difference ** 2, "  mean:", (difference ** 2).mean())

# 6. The loss of DINO: what the teacher says, and what the student says
teacher, student = np.array([0.7, 0.2, 0.1]), np.array([0.5, 0.3, 0.2])
print(f"cross entropy: {-(teacher * np.log(student)).sum():.2f}   if the student says the same as the teacher: {-(teacher * np.log(teacher)).sum():.2f}")

# 7. The teacher follows slowly
print(f"slow average: 0.99 * 2 + 0.01 * 3 = {0.99 * 2 + 0.01 * 3:.2f}   pause and try: 0.9 * 10 + 0.1 * 20 = {0.9 * 10 + 0.1 * 20:.0f}")

# 8. Centring: take away what is popular with every photo
answers, average = np.array([6, 3, 1]), np.array([5, 1, 1])
left = answers - average
print("\ncentring:", answers, "-", average, "=", left, "  the winner was answer", answers.argmax() + 1, "and is now answer", left.argmax() + 1)

# 9. Sharpening: divide by a low temperature
print("sharpening: shares without", percent(softmax(left)), "  with a temperature of one half", percent(softmax(left / 0.5)))

# 10. Sinkhorn-Knopp: two photos (rows), two answers (columns)
table = np.array([[8.0, 2.0], [6.0, 4.0]])
for step in range(1, 4):
    table = table / table.sum(axis=0, keepdims=True)           # every column by its sum
    table = table / table.sum(axis=1, keepdims=True)           # every row by its sum
    print(f"Sinkhorn, round {step}: photo 1 {percent(table[0])}   photo 2 {percent(table[1])}   sum of the columns {np.round(table.sum(axis=0), 2)}")

# 11. KoLeo: the closer the nearest neighbour, the larger the loss
for distance in (1.0, 0.5, 0.1):
    print(f"KoLeo: nearest neighbour at {distance}: loss {abs(np.log(distance)):.1f}")

# 12. The Gram matrix: ear, nose and tree, in the old and in the new network
old = np.array([[1, 0.8, 0.0], [0.8, 1, 0.1], [0.0, 0.1, 1]])
new = np.array([[1, 0.5, 0.4], [0.5, 1, 0.1], [0.4, 0.1, 1]])
print("\ndifferences squared:\n", np.round((new - old) ** 2, 2), "\nadded up:", round(((new - old) ** 2).sum(), 2))
