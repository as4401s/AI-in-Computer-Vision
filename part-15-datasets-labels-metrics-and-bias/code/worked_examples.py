"""Every small number that video 15 calculates by hand.

What it needs: numpy. Run: python code/worked_examples.py
"""
import numpy as np

from metrics import average_precision, calibration, iou

# 1. Do two people agree? Ten X-rays, both say ill five times, and they give the same answer eight times
a, b = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0]), np.array([1, 1, 1, 1, 0, 1, 0, 0, 0, 0])
same = (a == b).mean()
luck = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
print(f"same answer {same:.1f}, by luck {luck:.1f}, Cohen's kappa ({same:.1f} - {luck:.1f}) / (1 - {luck:.1f}) = {(same - luck) / (1 - luck):.1f}")

# 2. One thousand people, ten are ill. The model that always says healthy, and a better one
print(f"always healthy: accuracy {990 / 1000:.0%}, ill people found: 0")
tp, fn, fp, tn = 8, 2, 40, 950
precision, recall = tp / (tp + fp), tp / (tp + fn)
print(f"better model: accuracy {(tp + tn) / 1000:.1%}, recall {tp} / {tp + fn} = {recall:.0%}, precision {tp} / {tp + fp} = {precision:.0%}")
print(f"F1 = 2 * {precision:.2f} * {recall:.1f} / ({precision:.2f} + {recall:.1f}) = {2 * precision * recall / (precision + recall):.2f}, the simple mean would be {(precision + recall) / 2:.2f}")

# 3. Two boxes of 4 x 4 that share 2 x 4
print(f"IoU: 8 / (16 + 16 - 8) = 8 / 24 = {iou((0, 0, 4, 4), (2, 0, 6, 4)):.2f}")

# 4. Average precision: five boxes, sorted by score, three real objects
right = [True, True, False, True, False]
hits = np.cumsum(right)
for i, h in enumerate(hits, 1):
    print(f"after box {i}: precision {h}/{i} = {h / i:.2f}, recall {h}/3 = {h / 3:.2f}")
print(f"average precision {average_precision(right, [0.9, 0.8, 0.7, 0.6, 0.5], 3):.2f}")

# 5. Pause and try: 20 damaged parcels, 25 alarms, 15 are right
print(f"parcels: recall 15 / 20 = {15 / 20:.0%}, precision 15 / 25 = {15 / 25:.0%}")

# 6. Calibration error: 60 answers with 90 % (80 % are right), and 40 answers with 70 % (70 % are right)
confidence = np.array([0.9] * 60 + [0.7] * 40)
right = np.array([1] * 48 + [0] * 12 + [1] * 28 + [0] * 12)
error, _ = calibration(confidence, right, bins=5)
print(f"calibration error: 60 % * |0.9 - 0.8| + 40 % * |0.7 - 0.7| = {error:.2f}, that is {100 * error:.0f} points")
