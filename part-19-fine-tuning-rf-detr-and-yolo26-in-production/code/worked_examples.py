"""The small calculations of the video, step by step.

What it needs:   numpy
What to expect:  the numbers that we calculate by hand in the video
"""
import numpy as np
from calibration import bins, cool, ece
from measures import average_precision

print("0. Augmentation: one pixel with mixup, and a box after the perspective")
print(f"   0.5 x 200 + 0.5 x 100 = {.5 * 200 + .5 * 100:.0f}")
corners = np.array([[100, 100], [200, 120], [190, 210], [95, 190]])
print(f"   smallest and largest x: {corners[:, 0].min()} and {corners[:, 0].max()}, smallest and largest y: {corners[:, 1].min()} and {corners[:, 1].max()}")

print("1. Average precision: 4 pallets, 5 answers")
score, right, objects = [.95, .90, .80, .60, .40], [1, 1, 0, 1, 0], 4
for k in range(1, 6):
    print(f"   the {k} surest: precision {sum(right[:k])}/{k} = {sum(right[:k]) / k:.2f}, recall {sum(right[:k])}/{objects} = {sum(right[:k]) / objects:.2f}")
print(f"   by hand: 0.25 x 1 + 0.25 x 1 + 0.25 x 0.75 + 0.25 x 0 = {.25 + .25 + .25 * .75:.2f}, with 101 places: {average_precision(score, right, objects):.2f}")

print("2. mAP: the average over the limits, and then over the names")
print(f"   three limits 0.60, 0.50, 0.10: {np.mean([.6, .5, .1]):.2f}")

print("3. What does a mistake cost? The third answer is moved to the right place")
print(f"   0.25 x 1 + 0.25 x 1 + 0.25 x 1 + 0.25 x 1 = {average_precision(score, [1, 1, 1, 1, 0], objects):.2f}, so the mistake has cost {1 - .6875:.2f}")

print("4. Expected calibration error: 10 answers in two bins")
sure = np.array([.9] * 8 + [.6] * 2)
right = np.array([1] * 6 + [0] * 2 + [1, 0], float)
for n, s, r in bins(sure, right):
    print(f"   {n} answers: sure {s:.2f}, right {r:.2f}, gap {abs(s - r):.2f}")
print(f"   ECE = 0.8 x 0.15 + 0.2 x 0.10 = {ece(sure, right):.2f}")

print("5. The same answers with temperature 2")
for p in (.9, .6):
    print(f"   {p:.2f} -> {np.log(p / (1 - p)):.2f} -> {np.log(p / (1 - p)) / 2:.2f} -> {cool(np.array(p), 2):.2f}")
print(f"   ECE = {ece(cool(sure, 2), right):.2f}")

print("6. The last layer of RF-DETR for five names: 256 numbers go in, 6 come out")
print(f"   6 x 256 + 6 = {6 * 256 + 6:,}")

print("7. 100 answers, all 90 percent sure, 70 are right")
print(f"   ECE = {ece(np.full(100, .9), np.array([1] * 70 + [0] * 30, float)):.2f}")
