"""Find people with HOG and a linear classifier, the method of Dalal and Triggs (2005).

What it does : moves a window of 64 x 128 pixels over a real street scene in many sizes, describes every window with
               3,780 numbers, and lets a ready linear classifier say how much it looks like a person
What it needs: numpy and opencv-python
What to expect: most of the people nearby are found, and small people far away are missed
Run          : python code/find_people.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"

# --- 1. The descriptor and the ready classifier: one weight for every number, and one start value ------------------------
hog = cv2.HOGDescriptor()
weights = cv2.HOGDescriptor_getDefaultPeopleDetector()
hog.setSVMDetector(weights)
print("numbers per window:", hog.getDescriptorSize(), " weights:", len(weights))

for name in ("street_200", "street_600"):
    photo = cv2.imread(str(DATA / f"{name}.jpg"))
    # --- 2. Slide the window over the picture, and over smaller copies of the picture ------------------------------------
    boxes, scores = hog.detectMultiScale(photo, winStride=(8, 8), padding=(8, 8), scale=1.05, hitThreshold=0.3)
    print(name, "people found:", len(boxes), " scores:", [round(float(s), 1) for s in np.ravel(scores)])
    for x, y, w, h in boxes:
        cv2.rectangle(photo, (int(x), int(y)), (int(x + w), int(y + h)), (63, 210, 255), 3)
    cv2.imwrite(str(DATA / f"people_{name}.jpg"), photo)

# --- 3. The same score by hand, for one window: multiply, add, and add the start value -------------------------------------
photo = cv2.imread(str(DATA / "street_600.jpg"))
boxes, scores = hog.detectMultiScale(photo, winStride=(8, 8), padding=(8, 8), scale=1.05, hitThreshold=0.3)
x, y, w, h = boxes[int(np.argmax(scores))]
window = cv2.resize(photo[max(0, y): y + h, max(0, x): x + w], (64, 128), interpolation=cv2.INTER_AREA)
numbers = hog.compute(window).ravel()
print("by hand:", round(float(np.dot(numbers, np.ravel(weights)[:-1]) + np.ravel(weights)[-1]), 1))
print("saved data/people_street_200.jpg and data/people_street_600.jpg")
