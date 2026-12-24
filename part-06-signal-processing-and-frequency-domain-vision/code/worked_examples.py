"""The small examples of the video, one by one, with the same numbers.

What it does: the mean of nine pixels, the Gaussian weights, convolution against correlation,
one Sobel step, one gradient, the Fourier transform of four pixels, the false frequency of a fence,
max pooling with and without a blur, one Laplacian step, and one step of the bilateral filter.
What it needs: numpy and torch (only for the comparison with a network layer).
What to expect: every number that you heard in the video.
"""
import numpy as np
import torch
import torch.nn.functional as F

# ---- a mean of nine pixels: one wrong pixel almost disappears
block = np.array([[10, 12, 11], [9, 50, 10], [11, 13, 9]])
print("sum", block.sum(), " mean", block.mean())

# ---- the weights of a Gaussian filter with sigma 1, for a distance of 0, 1 and 2 pixels
sigma = 1
distance = np.array([0, 1, 2])
print("Gaussian weights", np.exp(-distance**2 / (2 * sigma**2)).round(2))

# ---- convolution against correlation
signal = np.array([0, 0, 1, 0, 0])
kernel = np.array([1, 2, 3])

print(np.correlate(signal, kernel, "same"))
print(np.convolve(signal, kernel, "same"))

s = torch.tensor(signal).float().view(1, 1, 5)
k = torch.tensor(kernel).float().view(1, 1, 3)
print(F.conv1d(s, k, padding=1).view(-1))

# ---- one step of the Sobel filter: dark (10) on the left, bright (90) on the right
sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
patch = np.array([[10, 10, 90]] * 3)
print("Sobel answer", (sobel_x * patch).sum())

# ---- the gradient as an arrow: length and direction
for gx, gy in ((30, 40), (60, 80)):
    print("strength", np.hypot(gx, gy), " direction", np.degrees(np.arctan2(gy, gx)).round(1), "degrees")

# ---- the Fourier transform of four pixels
pixels = np.array([9, 1, 9, 1])
print("mean", pixels @ np.array([1, 1, 1, 1]) / 4)
print("slow wave", pixels @ np.array([1, 0, -1, 0]))
print("quick wave", pixels @ np.array([1, -1, 1, -1]) / 4)
print("NumPy says", np.fft.fft(pixels).real / 4)

# ---- a fence with 300 boards in a picture that is 400 pixels wide
boards, samples = 300, 400
print("needed: more than", 2 * boards, "pixels. False boards:", abs(boards - samples))

# ---- max pooling: move the signal by one step and look what happens
x = torch.tensor([0., 0, 1, 1, 0, 0, 1, 1])
def pool(v):
    """the largest of each pair, then two steps further"""
    return v.view(-1, 2).max(1).values
def blur_pool(v):
    """the largest of each pair at every position, then the blur 1 2 1, then every second value"""
    largest = torch.maximum(v, v.roll(-1))
    return ((largest.roll(1) + 2 * largest + largest.roll(-1)) / 4)[::2]
print("normal ", pool(x).tolist(), pool(x.roll(-1)).tolist())
print("blurred", blur_pool(x).tolist(), blur_pool(x.roll(-1)).tolist())

# ---- the Laplacian on both sides of an edge
laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
print("dark side", (laplacian * np.array([[10, 10, 90]] * 3)).sum(), " bright side", (laplacian * np.array([[10, 90, 90]] * 3)).sum())

# ---- one step of the bilateral filter: my pixel is 100, the neighbours are 104 and 200
values = np.array([100., 104., 200.])
weights = np.exp(-(values - 100)**2 / (2 * 20**2))
print("weights", weights.round(2), " new value", (weights @ values / weights.sum()).round(1), " simple mean", values.mean().round(1))
