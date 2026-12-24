"""How fast are ORB and SIFT, and how much memory do they need?

What it does : takes the time for finding and describing 2,000 keypoints, and for comparing all of them
What it needs: numpy and opencv-python
What to expect: ORB is several times faster, and its descriptors are 16 times smaller. Your times will be different
Run          : python code/speed.py
"""
import time
from pathlib import Path

import cv2

DATA = Path(__file__).resolve().parent.parent / "data"
a, b = [cv2.imread(str(DATA / f"leuven{x}.jpg"), cv2.IMREAD_GRAYSCALE) for x in "AB"]
cv2.setNumThreads(1)

for name, tool, norm in (("ORB", cv2.ORB_create(2000), cv2.NORM_HAMMING), ("SIFT", cv2.SIFT_create(2000), cv2.NORM_L2)):
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        _, da = tool.detectAndCompute(a, None)
        _, db = tool.detectAndCompute(b, None)
        t1 = time.perf_counter()
        cv2.BFMatcher(norm).knnMatch(da, db, k=2)
        times.append((t1 - t0, time.perf_counter() - t1))
    find, match = [min(t) * 1000 for t in zip(*times)]
    print(f"{name:4s} find and describe {find:4.0f} ms  match {match:4.0f} ms  bytes {da.nbytes + db.nbytes:,}")
