"""Find the corners of a building, first with our own formula and then with OpenCV.

What it does : calculates the Harris corner score of every pixel of a real photo, keeps the best pixel of every
               small neighbourhood, and compares three single places: a flat wall, the edge of a pillar and the corner of a window
What it needs: numpy and opencv-python
What to expect: a flat place gets a score near zero, an edge gets a negative score, a corner gets a large positive one
Run          : python code/corners.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
photo = cv2.imread(str(DATA / "building.jpg"))
grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255

# --- 1. How does the brightness change to the right and downwards? ------------------------------------------------
gx = cv2.Sobel(grey, cv2.CV_32F, 1, 0)
gy = cv2.Sobel(grey, cv2.CV_32F, 0, 1)

# --- 2. The three numbers of the matrix M, added up in a soft window around every pixel -----------------------------
A = cv2.GaussianBlur(gx * gx, (0, 0), 2)
B = cv2.GaussianBlur(gx * gy, (0, 0), 2)
C = cv2.GaussianBlur(gy * gy, (0, 0), 2)

# --- 3. The Harris score: determinant minus k times the trace squared -------------------------------------------------
R = A * C - B * B - 0.05 * (A + C) ** 2

# --- 4. Keep a pixel only if it is the best one around, and good enough ------------------------------------------------
best = cv2.dilate(R, np.ones((9, 9)))
corners = np.argwhere((R == best) & (R > 0.01 * R.max()))
print("pixels:", grey.size, " corners:", len(corners))

# --- 5. Shi and Tomasi take the smaller one of the two eigenvalues ---------------------------------------------------------
small = (A + C) / 2 - np.sqrt(((A - C) / 2) ** 2 + B ** 2)
large = (A + C) / 2 + np.sqrt(((A - C) / 2) ** 2 + B ** 2)
if __name__ == "__main__":
    # three single places in the photo: (row y, column x)
    places = {"wall": (60, 700), "edge": (468, 528), "corner": (261, 791)}
    for name, (y, x) in places.items():
        print(f"{name:6s} at x={x:3d} y={y:3d}: large {large[y, x]:.2f}  small {small[y, x]:.2f}  Harris score {R[y, x]:+.2f}")

    found = cv2.goodFeaturesToTrack(grey, 500, 0.05, 8)
    print("Shi and Tomasi in OpenCV:", len(found), "corners")

    for y, x in corners:
        cv2.circle(photo, (int(x), int(y)), 5, (63, 210, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(DATA / "corners_building.png"), photo)
    print("saved data/corners_building.png")
