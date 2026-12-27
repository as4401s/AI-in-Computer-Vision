"""The small calculations of the video, step by step.

What it needs:   numpy
What to expect:  the numbers that we calculate by hand in the video
"""
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


print("1. A thing in the photo and two words, compared with the dot product")
thing = np.array([.8, .6])
for word, numbers in (("a mug", [.9, .4]), ("a spoon", [.1, 1.0])):
    a, b = thing * numbers
    print(f"   {word:10s} {thing[0]} x {numbers[0]} + {thing[1]} x {numbers[1]} = {a:.2f} + {b:.2f} = {a + b:.2f}")

print("2. Pause and try: a cat or a dog?")
thing = np.array([.6, .8])
for word, numbers in (("a cat", [1.0, .0]), ("a dog", [.5, .9])):
    a, b = thing * numbers
    print(f"   {word:10s} {a:.2f} + {b:.2f} = {a + b:.2f}")

print("3. The words choose the places: 4 places, 2 word pieces, the best 2 places win")
score = np.array([[.6, .7], [.2, .1], [.8, .9], [.1, .4]])
best = score.max(axis=1)
print("   largest value of each place:", best, "  chosen places:", np.argsort(-best)[:2] + 1)

print("4. The dimmer of YOLO-World: a place with the strength 10 and three words")
for place, fits in (("A", [-2, .5, 2]), ("B", [-2, -1, -3])):
    print(f"   place {place}: largest {max(fits)}, sigmoid {sigmoid(max(fits)):.2f}, new strength {10 * sigmoid(max(fits)):.1f}")

print("5. A box as four words of Florence-2: a photo with 640 x 480 pixels")
box, size = np.array([320, 120, 480, 360]), np.array([640, 480, 640, 480])
print("  ", box, "->", " ".join(f"<loc_{int(v)}>" for v in box / size * 1000))

print("6. The price of labels: 10,523 boxes, 10 seconds each")
print(f"   {10523 * 10:,} seconds = {10523 * 10 / 3600:.0f} hours")

print("7. Consensus: three detectors, at least two votes")
boxes, sure = np.array([[100, 100, 200, 200], [104, 96, 204, 204], [96, 104, 208, 196]]), [.80, .60, .50]
print("   box:", np.median(boxes, axis=0), "  certainty:", round(float(np.mean(sure)), 2))
