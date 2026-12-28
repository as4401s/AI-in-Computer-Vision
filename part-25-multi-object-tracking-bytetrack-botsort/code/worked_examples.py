"""Every small number that video 25 calculates by hand. Needs only NumPy (and SciPy for the last matching).

What to expect:  one block per example, with the same numbers as in the video
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

print("1. One step of the Kalman filter, by hand")
place, speed, seen = 100, 10, 115
guess = place + speed
unsure_guess, unsure_look = 9, 3                               # squared: how wrong can the guess and the detector be?
gain = unsure_guess / (unsure_guess + unsure_look)
new = guess + gain * (seen - guess)
print(f"   guess {guess}, seen {seen}, gain {unsure_guess} / ({unsure_guess} + {unsure_look}) = {gain:.2f}")
print(f"   new place {guess} + {gain:.2f} * {seen - guess} = {new:.2f}")
print(f"   the new uncertainty: (1 - {gain:.2f}) * {unsure_guess} = {(1 - gain) * unsure_guess:.2f}")

print("\n2. Is this box possible? Twelve pixels, measured in steps of uncertainty")
for step in (4, 12):
    d = (12 / step) ** 2
    print(f"   +- {step:2d} pixels: 12 / {step} = {12 / step:.0f} step{"s" if step < 12 else " "}, squared {d:.0f}   {'surprising' if d > 3.84 else 'normal'}")
print("   the limit for one number is 3.84 (95 %), for the four numbers of a box it is 9.49")

print("\n3. Pause and try: guess 200, seen 208, gain 0.5")
print(f"   200 + 0.5 * (208 - 200) = {200 + .5 * (208 - 200):.0f}")


def iou(a, b):
    """Boxes as [left, top, right, bottom]."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    both = max(w, 0) * max(h, 0)
    return both / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - both)


print("\n4. Two rounds, by hand (ByteTrack)")
guesses = {1: [0, 0, 40, 20], 2: [100, 0, 140, 20], 3: [200, 0, 240, 20]}
boxes = [([4, 0, 44, 20], .9), ([98, 2, 138, 22], .8), ([206, 0, 246, 20], .3), ([300, 40, 320, 60], .2)]
table = np.array([[iou(g, b) for b, _ in boxes] for g in guesses.values()])
print("   overlaps (rows: tracks, columns: boxes)")
for n, row in zip(guesses, table):
    print(f"   track {n}: " + "  ".join(f"{v:.2f}" for v in row))
left = list(guesses)
for name, wanted in (("first round, the sure boxes", lambda s: s >= .6), ("second round, the unsure boxes", lambda s: s < .6)):
    columns = [i for i, (_, s) in enumerate(boxes) if wanted(s)]
    t = np.array([[table[n - 1, i] for i in columns] for n in left])
    pairs = [(left[r], columns[c]) for r, c in zip(*linear_sum_assignment(-t)) if t[r, c] > .2]
    print(f"   {name}: " + ", ".join(f"box {i + 1} (score {boxes[i][1]}) -> track {n}" for n, i in pairs))
    used = {i for _, i in pairs}
    left = [n for n in left if n not in {p[0] for p in pairs}]
    if name.startswith("second"):
        print("   thrown away: " + ", ".join(f"box {i + 1}" for i in columns if i not in used))

print("\n5. Do they look the same? Multiply in pairs, and add (cosine similarity)")
track, one, two = np.array([.6, .8, 0]), np.array([.8, .6, 0]), np.array([0, .6, .8])
print(f"   box 1: .6 * .8 + .8 * .6 + 0 = {track @ one:.2f}")
print(f"   box 2: 0 + .8 * .6 + 0 = {track @ two:.2f}")

print("\n6. The cost of a pair in BoT-SORT")
for overlap, look in ((.6, .96), (.55, .48), (.05, .96)):
    place, other = 1 - overlap, 1 - look
    counts = other < .25 and place < .9
    cost = min(place, other / 2) if counts else place
    print(f"   overlap {overlap:.2f}, look {look:.2f}: place {place:.2f}, half of the look {other / 2:.2f}   cost {cost:.2f}")

print("\n7. The look of a track changes slowly")
print(f"   0.9 * 0.60 + 0.1 * 0.80 = {.9 * .6 + .1 * .8:.2f}")

print("\n8. HOTA: found and kept")
for found, kept in ((1., .5), (.81, 1.)):
    print(f"   square root of {found:.2f} * {kept:.2f} = {np.sqrt(found * kept):.2f}")

print("\n9. A track waits for thirty pictures")
print(f"   30 pictures at 30 per second: {30 / 30:.0f} second; 12 pictures: {12 / 30:.1f} seconds")
