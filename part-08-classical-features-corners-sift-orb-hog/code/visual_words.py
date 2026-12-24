"""Which photo of an album shows the same place? A bag of visual words.

What it does : collects SIFT descriptors from 18 photos, groups them into 200 "words" with k-means, counts how often
               every word appears in every photo, and compares the counts with the counts of a new photo
What it needs: numpy and opencv-python
What to expect: the new photo of the street gets the best score with the other photo of the same street
Run          : python code/visual_words.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
sift = cv2.SIFT_create(800)


def describe(path):
    """Read one photo and return its SIFT descriptors. The square root makes strong numbers less loud (RootSIFT)."""
    photo = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    photo = cv2.resize(photo, None, fx=640 / max(photo.shape), fy=640 / max(photo.shape), interpolation=cv2.INTER_AREA)
    d = sift.detectAndCompute(photo, None)[1]
    return np.sqrt(d / d.sum(axis=1, keepdims=True)).astype(np.float32)


# --- 1. The album: 18 photos of 18 different things --------------------------------------------------------------------
album = sorted((DATA / "album").glob("*.jpg"))
descriptors = [describe(p) for p in album]
print("photos:", len(album), " descriptors:", sum(len(d) for d in descriptors))

# --- 2. The dictionary: 200 typical descriptors, found with k-means -------------------------------------------------------
cv2.setRNGSeed(0)
stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
_, _, words = cv2.kmeans(np.vstack(descriptors), 200, None, stop, 2, cv2.KMEANS_PP_CENTERS)
print("dictionary:", words.shape)


# --- 3. Count the words of a photo -------------------------------------------------------------------------------------------
def count(d):
    """Give every descriptor to the nearest word, and count how often each word appears."""
    nearest = np.argmin(((d[:, None] - words[None]) ** 2).sum(axis=2), axis=1)
    return np.bincount(nearest, minlength=len(words)).astype(np.float64)


table = np.stack([count(d) for d in descriptors])
rare = np.log(len(album) / np.maximum((table > 0).sum(axis=0), 1))       # words that are everywhere say nothing

# --- 4. The new photo: count its words, and compare with the album ------------------------------------------------------------
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
new = count(describe(DATA / "leuvenB.jpg"))
scores = unit(table * rare) @ unit(new * rare)
for i in np.argsort(-scores)[:5]:
    print(f"{album[i].stem:12s} {scores[i]:.2f}")
