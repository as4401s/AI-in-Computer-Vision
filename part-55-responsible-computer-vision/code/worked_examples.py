"""
All the small numbers of Video 55, to calculate along   (only numpy)

Run: python worked_examples.py
"""
import numpy as np

print("1. False alarms in a station")
people, names, wrong = 100_000, 1_000, 1 / 1_000_000
print(f"   {people:,} people x {names:,} names = {people * names:,} comparisons, {people * names * wrong:.0f} false alarms every day")

print("2. The average hides a group")
right_a, right_b = 900 * .99, 100 * .65
print(f"   group A: {right_a:.0f} of 900, group B: {right_b:.0f} of 100, together: {(right_a + right_b) / 1000:.1%}")

print("3. Many small pushes")
n, push = 224 * 224 * 3, 1e-4
print(f"   {n:,} numbers, all in the same direction: {n * push:.0f}")
print(f"   all in random directions: about {np.sqrt(n) * push:.2f}")

print("4. Grad-CAM with two maps")
maps = np.array([[[4, 0], [0, 0]], [[0, 3], [0, 0]]])
weight = np.array([2, -1])
added = (weight[:, None, None] * maps).sum(0)
print("   added up:", added.tolist(), " after ReLU:", np.maximum(added, 0).tolist())

print("5. Energy for 1,000 pictures (Luccioni and others, 2024)")
litre = 4186 * (100 - 15) / 3.6e6                               # kWh to bring one litre of water from 15 to 100 degrees
print(f"   sorting: 0.007 kWh = {.007 / litre * 1000:.0f} ml of boiling water")
print(f"   painting: 2.907 kWh = {2.907 / litre:.0f} litres, {2.907 / .007:.0f} times more")

print("6. Question 1")
print(f"   10,000 people x 100 names / 100,000 = {10_000 * 100 / 100_000:.0f} false alarms")
