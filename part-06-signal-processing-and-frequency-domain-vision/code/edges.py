"""Finds the edges of a real photo in three ways: Sobel, Scharr, and the detector of John Canny.

What it does: calculates the gradient of a guitar, measures how fair Sobel and Scharr are in every direction,
builds Canny's detector step by step, and compares it with the one in OpenCV.
What it needs: numpy, opencv-python. Input: data/guitar.png.
What to expect: the numbers of the video, and the pictures data/edges_*.png.
"""
from pathlib import Path
import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"

# ---- the gradient with Sobel
img = cv2.imread(str(DATA / "guitar.png"), cv2.IMREAD_GRAYSCALE)
gx = cv2.Sobel(img, cv2.CV_32F, 1, 0)
gy = cv2.Sobel(img, cv2.CV_32F, 0, 1)

strength = np.hypot(gx, gy)
direction = np.degrees(np.arctan2(gy, gx))

i = strength.argmax()
print(strength.flat[i].round(), direction.flat[i].round())
cv2.imwrite(str(DATA / "edges_sobel.png"), np.clip(strength * 0.45, 0, 255).astype(np.uint8))

# ---- how fair are the two filters? fine waves (4 pixels long) at every angle from 0 to 90 degrees
rows, cols = np.mgrid[-24:25, -24:25].astype(float)
filters = {"Sobel": np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]), "Scharr": np.array([[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]])}
for name, kernel in filters.items():
    worst = 0
    for angle in range(91):
        a = np.radians(angle)
        patch = np.sin(2 * np.pi * (cols * np.cos(a) + rows * np.sin(a)) / 4)[23:26, 23:26]
        found = np.degrees(np.arctan2((kernel.T * patch).sum(), (kernel * patch).sum()))
        worst = max(worst, abs(found - angle))
    print(f"{name}: the direction is wrong by up to {worst:.2f} degrees")

# ---- our own Canny, in four steps
def our_canny(gray, low, high, sigma):
    """returns a picture that is True on every edge pixel"""
    # step 1: smooth
    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    # step 2: gradient, its strength and its direction (rounded to 0, 45, 90 or 135 degrees)
    gx, gy = cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1)
    strength = np.hypot(gx, gy)
    sector = np.round(((np.degrees(np.arctan2(gy, gx)) + 180) % 180) / 45).astype(int) % 4
    # step 3: keep a pixel only if it is stronger than its two neighbours along the arrow
    h, w = strength.shape
    padded = np.pad(strength, 1)
    thin = np.zeros_like(strength)
    for k, (dy, dx) in {0: (0, 1), 1: (1, 1), 2: (1, 0), 3: (1, -1)}.items():
        ahead = padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        behind = padded[1 - dy:1 - dy + h, 1 - dx:1 - dx + w]
        top = (sector == k) & (strength >= ahead) & (strength > behind)
        thin[top] = strength[top]
    # step 4: two limits; a weak pixel stays only when its line contains a certain pixel
    certain, possible = thin >= high, thin >= low
    _, label = cv2.connectedComponents(possible.astype(np.uint8), connectivity=8)
    keep = np.unique(label[certain])
    edges = np.isin(label, keep[keep > 0])
    print("above the low limit:", (strength > low).sum(), " after thinning:", (thin > low).sum())
    print("certain:", certain.sum(), " in between:", (possible & ~certain).sum(), " of these connected:", (edges & ~certain).sum())
    return edges

ours = our_canny(img, 50, 120, 1.4)
cv2.imwrite(str(DATA / "edges_canny.png"), ours.astype(np.uint8) * 255)

# ---- the same with OpenCV
smooth = cv2.GaussianBlur(img, (0, 0), 1.4)
edges = cv2.Canny(smooth, 50, 120, L2gradient=True)
print("OpenCV finds", (edges > 0).sum(), "edge pixels")
print(f"{100 * (ours & (edges > 0)).sum() / ours.sum():.0f} % of ours are the same")

# ---- noise is full of edges: smooth first, then search
noisy = np.clip(img + np.random.RandomState(1).normal(0, 20, img.shape), 0, 255).astype(np.float32)
for name, picture in (("noise", noisy), ("noise, then Gaussian", cv2.GaussianBlur(noisy, (0, 0), 1.6))):
    m = np.hypot(cv2.Sobel(picture, cv2.CV_32F, 1, 0), cv2.Sobel(picture, cv2.CV_32F, 0, 1))
    print(f"{name}: {100 * (m > 60).mean():.0f} % of the pixels look like an edge")
