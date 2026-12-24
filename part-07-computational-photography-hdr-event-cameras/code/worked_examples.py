"""The small examples of the video, one by one, with the same numbers.

What it does: stops and decibels, the range of a sensor, one pixel merged from three photos, tone mapping,
the noise after a merge, the weight of a tile, motion blur, one pixel of an event camera, one event shared
between two boxes, and the parameters of the first layer of RVT.
What it needs: numpy. What to expect: every number that you heard in the video.
"""
import numpy as np

# ---- dynamic range in stops and in decibels
for ratio in (1000, 171_000):
    print(f"{ratio} to 1: {np.log2(ratio):.1f} stops, {20 * np.log10(ratio):.0f} decibels")
print("a bucket for 12,000 electrons with a noise of 6:", round(np.log2(12000 / 6), 1), "stops")

# ---- one pixel, three photos: value 0 to 100, exposure time 1, 8 and 64
value = np.array([3, 16, 100])
time = np.array([1, 8, 64])
weight = np.minimum(value, 100 - value)              # the distance to the nearer end
print("each photo says", value / time, " weights", weight)
print("light", round((weight * value / time).sum() / weight.sum(), 2))

# ---- tone mapping: L / (1 + L)
for L in (0.1, 1, 100):
    print(f"tone mapping of {L}: {L / (1 + L):.2f}")

# ---- the mean of N photos: the noise gets smaller by the root of N
rng = np.random.default_rng(0)
for n in (1, 4, 9, 100):
    photos = 50 + rng.normal(0, 10, (n, 100_000))
    print(f"{n:>3} photos: noise {photos.mean(0).std():.1f}")

# ---- how much do we trust a tile? difference d, expected noise s
for d in (0, 1, 3):
    print(f"difference {d} x noise: weight {1 / (1 + d**2):.1f}")

# ---- motion: blur while the shutter is open, and the blind time between two pictures
print("blur", 8 * 0.020, "m, blind", round(10 * 0.033, 2), "m")

# ---- one pixel of an event camera, threshold 0.2
for old, new in ((100, 130), (1000, 1300), (10, 13), (50, 55)):
    c = np.log(new / old)
    print(f"{old} -> {new}: change {c:.2f}", "event" if abs(c) > 0.2 else "silence")

# ---- one event at 35 ms, shared between two of five boxes (we count from zero)
place = (5 - 1) * 35 / 100
box = int(place)
print("place", place, f" box {box} gets {1 - (place - box):.1f}, box {box + 1} gets {place - box:.1f}")

# ---- the first layer of RVT: window 7 x 7, 20 channels in, 64 channels out
print("parameters", (7 * 7 * 20 + 1) * 64)
