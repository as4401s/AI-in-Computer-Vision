"""Find a face with a cascade of simple tests, the method of Viola and Jones (2001).

What it does : shows the trick of the integral image, then lets a ready cascade look for a face in the photo of a
               statue, and counts how many windows survive every stage
What it needs: numpy and opencv-python. The ready cascade is in the data folder
What to expect: almost all windows are thrown away in the first few stages. The face gets 13 votes, and two false faces
               get 5 votes each. If we ask for more than five votes, only the face of the statue is left
Run          : python code/statue_cascade.py
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
photo = cv2.imread(str(DATA / "statue.jpg"))
grey = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)

# --- 1. The integral image: the sum of any rectangle with only four numbers ------------------------------------------------
total = cv2.integral(grey)
y0, x0, y1, x1 = 100, 200, 160, 260
print("sum of 3,600 pixels:", int(grey[y0:y1, x0:x1].sum()),
      " with four numbers:", int(total[y1, x1] - total[y0, x1] - total[y1, x0] + total[y0, x0]))

# --- 2. The cascade file: how many simple tests does every stage have? --------------------------------------------------------
root = ET.parse(DATA / "haarcascade_frontalface_alt2.xml").getroot()
stages = root.find("cascade").find("stages")
tests = [int(s.find("maxWeakCount").text) for s in stages]
print("stages:", len(tests), " tests per stage:", tests, " all tests:", sum(tests))

# --- 3. Look for the face -------------------------------------------------------------------------------------------------------
cascade = cv2.CascadeClassifier(str(DATA / "haarcascade_frontalface_alt2.xml"))
for limit in (4, 5):
    boxes, votes = cascade.detectMultiScale2(grey, scaleFactor=1.1, minNeighbors=limit)
    print(f"more than {limit} votes:", [(tuple(int(v) for v in b), int(n)) for b, n in zip(boxes, votes)])

# --- 4. Count: how many windows survive every stage? We run the same tests ourselves, on smaller and smaller copies ----------------
features = [[[float(v) for v in r.text.split()] for r in f.find("rects")] for f in root.find("cascade").find("features")]


def survivors(small):
    """Let every 20 x 20 window of one picture walk through the stages. Returns how many are left after each stage."""
    s = cv2.integral(small).astype(np.float64)
    q = cv2.integral(small.astype(np.float64) ** 2)
    ys, xs = [v.ravel() for v in np.mgrid[0: small.shape[0] - 20, 0: small.shape[1] - 20]]
    box = lambda t, x, y, w, h: t[y + h, x + w] - t[y, x + w] - t[y + h, x] + t[y, x]
    area = 18 * 18
    mean = box(s, xs + 1, ys + 1, 18, 18) / area
    spread = np.sqrt(np.maximum(box(q, xs + 1, ys + 1, 18, 18) / area - mean ** 2, 1)) * area
    left, work = [len(xs)], 0
    for stage in stages:
        points = np.zeros(len(xs))
        trees = stage.find("weakClassifiers")
        work += len(xs) * len(trees)
        for tree in trees:
            node = [float(v) for v in tree.find("internalNodes").text.split()]
            leaf = np.array([float(v) for v in tree.find("leafValues").text.split()])
            answer = np.zeros(len(xs), int)                         # start at the first question
            done = np.zeros(len(xs), bool)
            for _ in range(len(node) // 4):
                nxt = answer.copy()
                for k in range(len(node) // 4):
                    here = ~done & (answer == k)
                    if not here.any():
                        continue
                    go_left, go_right, number, limit = node[4 * k: 4 * k + 4]
                    value = sum(w * box(s, xs[here] + int(x), ys[here] + int(y), int(a), int(b))
                                for x, y, a, b, w in features[int(number)])
                    nxt[here] = np.where(value < limit * spread[here], int(go_left), int(go_right))
                done |= nxt <= 0
                answer = nxt
            points += leaf[-answer]
        keep = points >= float(stage.find("stageThreshold").text)
        xs, ys, spread = xs[keep], ys[keep], spread[keep]
        left.append(len(xs))
    return np.array(left), work


count, work, small = np.zeros(len(tests) + 1, int), 0, grey
while min(small.shape) > 60:
    n, w = survivors(small)
    count, work = count + n, work + w
    small = cv2.resize(grey, None, fx=small.shape[1] / grey.shape[1] / 1.1, fy=small.shape[1] / grey.shape[1] / 1.1,
                       interpolation=cv2.INTER_AREA)
print("windows:", int(count[0]))
print("left after stage 1, 2, 3, 5, 10, 20:", [int(count[i]) for i in (1, 2, 3, 5, 10, 20)])
print("tests per window:", round(work / count[0], 1), "instead of", sum(tests))

if __name__ == "__main__":
    for x, y, w, h in boxes:
        cv2.rectangle(photo, (int(x), int(y)), (int(x + w), int(y + h)), (63, 210, 255), 4)
    cv2.imwrite(str(DATA / "face_statue.jpg"), photo)
    print("saved data/face_statue.jpg")
