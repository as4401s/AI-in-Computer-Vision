"""Every small number that the video calculates by hand.

What it needs:   only NumPy
What to expect:  a few lines per topic, in less than one second
"""
import math
import numpy as np


def iou_parts(a, b):
    """Shared area and total covered area of two boxes [left, top, right, bottom]."""
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))      # how far they overlap from left to right
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))     # and from top to bottom
    shared = width * height
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return shared, area(a) + area(b) - shared


print("--- IoU: how well do two boxes fit?")
truth, guess = [0, 0, 6, 4], [1, 1, 7, 5]
shared, union = iou_parts(truth, guess)
print(f"IoU = {shared} / {union} = {shared / union:.2f}")
truth2, guess2 = [0, 0, 4, 4], [1, 0, 5, 4]
s2, u2 = iou_parts(truth2, guess2)
print(f"pause and try: {s2} / {u2} = {s2 / u2:.2f}")

print("\n--- How many anchors? (photo 800 x 1216 pixels inside of RetinaNet)")
total = 0
for level, stride in zip(("P3", "P4", "P5", "P6", "P7"), (8, 16, 32, 64, 128)):
    rows, cols = math.ceil(800 / stride), math.ceil(1216 / stride)
    total += rows * cols
    print(f"{level}: one step is {stride:3d} pixels, {rows:3d} x {cols:3d} = {rows * cols:6,d} places")
print(f"all places {total:,d}, times 9 anchors = {total * 9:,d}")

print("\n--- How a network writes a box: four small numbers for one anchor")
ax, ay, aw, ah = 100, 100, 80, 40                           # anchor: centre, width, height
tx, ty, tw, th = 0.10, -0.25, 0.20, 0.0                     # what the network says
x, y, w, h = ax + tx * aw, ay + ty * ah, aw * math.exp(tw), ah * math.exp(th)
print(f"centre ({x:.0f}, {y:.0f}), width {w:.0f}, height {h:.0f}")

print("\n--- Parameters, counted by hand")
print(f"RPN, one 3 x 3 convolution, 256 to 256:  256 x 256 x 9 + 256 = {256 * 256 * 9 + 256:,d}")
print(f"box head, first dense layer:  256 x 7 x 7 x 1,024 + 1,024 = {256 * 49 * 1024 + 1024:,d}")
print(f"RetinaNet, last layer for the names:  256 x 9 x (9 x 91) + 819 = {256 * 9 * 819 + 819:,d}")

print("\n--- Many easy boxes against a few hard ones (cross-entropy)")
easy, hard = 100_000, 100
ce = lambda p: -math.log(p)                                 # p is the probability of the right answer
fl = lambda p: (1 - p) ** 2 * -math.log(p)                  # focal loss with gamma = 2, without the weight alpha
print(f"100,000 easy boxes, right answer with 99 %: {easy} x {ce(.99):.4f} = {easy * ce(.99):,.0f}")
print(f"100 hard boxes, right answer with 10 %: {hard} x {ce(.1):.2f} = {hard * ce(.1):,.0f}")
print("\n--- The same with focal loss")
print(f"easy: {easy} x {fl(.99):.7f} = {easy * fl(.99):.2f}")
print(f"hard: {hard} x {fl(.1):.3f} = {hard * fl(.1):,.0f}")
for p in (.9, .99, .5, .1):
    print(f"right answer with {p:.0%}: factor (1 - {p}) squared = {(1 - p) ** 2:.4f}, cross-entropy {ce(p):.3f}, focal loss {fl(p):.4f}")

print("\n--- Varifocal loss: the target is the IoU")
q, p = .8, .5                                               # the box fits with 0.8, the network says 0.5
bce = -(q * math.log(p) + (1 - q) * math.log(1 - p))
print(f"object, IoU {q}, score {p}: {q} x {bce:.3f} = {q * bce:.3f}")
p = .1
print(f"background, score {p}: 0.75 x {p} squared x {-math.log(1 - p):.3f} = {.75 * p ** 2 * -math.log(1 - p):.6f}")

print("\n--- Four box losses for two boxes that don't touch")
a = [0, 0, 2, 2]
for b in ([4, 0, 6, 2], [10, 0, 12, 2]):
    s, u = iou_parts(a, b)
    hull = (max(a[2], b[2]) - min(a[0], b[0])) * (max(a[3], b[3]) - min(a[1], b[1]))
    print(f"IoU = {s} / {u} = {s / u:.0f}, so the IoU loss is {1 - s / u:.0f}")
    giou = s / u - (hull - u) / hull
    print(f"frame around both: {hull}, empty part {hull - u}, GIoU = 0 - {hull - u} / {hull} = {giou:.2f}, loss {1 - giou:.2f}")
d2 = 4 ** 2 + 0 ** 2                                        # distance of the two centres, squared
c2 = 6 ** 2 + 2 ** 2                                        # diagonal of the frame, squared
print(f"centres: {d2}, diagonal: {c2}, DIoU = 0 - {d2} / {c2} = {-d2 / c2:.2f}, loss {1 + d2 / c2:.2f}")
print("CIoU, box 40 x 20 against 20 x 40, same centre:")
v = 4 / math.pi ** 2 * (math.atan(40 / 20) - math.atan(20 / 40)) ** 2
i = 400 / (800 + 800 - 400)
alpha = v / (1 - i + v)
print(f"  IoU {i:.2f}, v = {v:.3f}, alpha = {alpha:.3f}, CIoU = {i - alpha * v:.3f}, loss {1 - i + alpha * v:.2f}")

print("\n--- The same L1 error, but a different fit")
for name, size in (("near bus", 200), ("far car", 20)):
    t, g = np.array([0, 0, size, size]), np.array([10, 10, size + 10, size + 10])      # 10 pixels right, 10 pixels down
    s, u = iou_parts(t.tolist(), g.tolist())
    print(f"{name}, {size} x {size} pixels: L1 error {np.abs(g - t).sum()}, IoU {s} / {u} = {s / u:.2f}")

print("\n--- Non-maximum suppression by hand")
boxes = {"A": ([10, 10, 50, 50], .95), "B": ([14, 12, 54, 52], .90), "C": ([60, 10, 100, 50], .80), "D": ([12, 8, 50, 48], .70), "E": ([64, 14, 104, 54], .60)}
left, keep = sorted(boxes, key=lambda k: -boxes[k][1]), []
while left:
    best = left.pop(0)
    keep.append(best)
    for other in left[:]:
        s, u = iou_parts(boxes[best][0], boxes[other][0])
        print(f"{best} against {other}: IoU {s / u:.2f}", "-> cross it out" if s / u > .5 else "-> stays")
        if s / u > .5:
            left.remove(other)
print("kept:", keep)

print("\n--- Soft-NMS: the score goes down instead")
for i in (.3, .6, .8):
    print(f"score 0.80, IoU {i}: 0.80 x exp(-{i} x {i} / 0.5) = {.8 * math.exp(-i * i / .5):.2f}")
