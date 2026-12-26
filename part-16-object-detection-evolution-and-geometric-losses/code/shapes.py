"""The shape of every map in the feature pyramid of Faster R-CNN, and the number of parameters.

What it needs:   torch, torchvision, pillow (and code/detectors.py)
What to expect:  five lines with [channels, rows, columns], and one line with the parameters, after about 10 seconds
"""
from detectors import count, features, load, photo

model = load("Faster R-CNN")
batch, maps = features(model, photo("street.jpg"))

for i, m in enumerate(maps):
    print(f"P{2 + i}", list(m.shape[1:]))
print(f"{count(model):,d} parameters")
