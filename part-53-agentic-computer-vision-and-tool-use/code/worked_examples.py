"""
All small numbers of Video 53, calculated by hand. Needs only NumPy. Run: python worked_examples.py
"""
import numpy as np

print("1. A photo becomes tokens")
for name, w, h in (("the whole photo", 3840, 2160), ("made three times smaller", 1280, 720)):
    print(f"   {name}: {w} x {h} = {w * h:,} pixels, in squares of 32 x 32: {w * h // 1024:,} tokens")
digit = 7                                       # so many pixels is one digit wide in the big photo
print(f"   a digit: {digit} pixels wide, and in the small photo {digit / 3:.1f}")

print("2. The ruler of the doctor: one pixel is 0.385 mm")
pixels = 91                                     # so many pixels SAM has marked, from left to right
print(f"   {pixels} pixels x 0.385 mm = {pixels * .385:.0f} mm")

print("3. The check digit: times 3, 1, 3, 1, 3, 1, 3, and up to the next full ten")


def check(number):
    parts = [int(d) * (1 if i % 2 else 3) for i, d in enumerate(number[:7])]
    print(f"   {number}: {' + '.join(map(str, parts))} = {sum(parts)}, missing to the next ten: {-sum(parts) % 10}, on the label: {number[7]}")


for n in ("20021757", "20021767"):
    check(n)

print("4. The second ruler: a label is 26 cm wide")
focal = 1080 / np.tan(np.radians(20))           # the camera: 2160 pixels high, 40 degrees from top to bottom
for px in (150, 300):
    print(f"   focal length {focal:.0f} pixels x 26 cm / {px} pixels = {focal * .26 / px:.1f} metres")

print("5. Ten steps")
for name, p in (("without a critic", .95), ("the critic sees 8 of 10 mistakes, and we try again", .95 + .05 * .8 * .95)):
    print(f"   {name}: one step {p:.3f}, ten steps {p ** 10:.2f}")
print(f"   quiz: 0.9 x 0.9 = {.9 * .9:.2f}")
