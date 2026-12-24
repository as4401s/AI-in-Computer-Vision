"""Straighten the photo of a form with ORB, RANSAC and a homography (document alignment).

What it does : draws an empty delivery note and a filled one, tilts the filled one like a photo on a desk, adds a shadow
               and noise, finds the pairs with the empty form, and pulls the photo flat again
What it needs: numpy and opencv-python. The form is drawn by this program, so we know the right answer
What to expect: the four corners of the form come back with an error of about two pixels in a photo of 1200 x 900
Run          : python code/straighten_form.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
W, H = 620, 877                                                    # an A4 page with 75 pixels per inch
INK, PEN = (40, 34, 30), (150, 60, 20)


def write(page, text, x, y, size=0.6, colour=INK, thick=1, font=cv2.FONT_HERSHEY_DUPLEX):
    cv2.putText(page, text, (x, y), font, size, colour, thick, cv2.LINE_AA)


def form():
    """Draw the empty delivery note."""
    page = np.full((H, W, 3), 250, np.uint8)
    cv2.rectangle(page, (40, 40), (110, 96), (60, 140, 230), -1)
    cv2.line(page, (40, 68), (110, 68), (250, 250, 250), 4)
    cv2.line(page, (75, 40), (75, 96), (250, 250, 250), 4)
    write(page, "DELIVERY NOTE", 135, 82, 1.15, thick=2)
    for i, name in enumerate(("Name", "Street", "City", "Number", "Date")):
        y = 150 + 58 * i
        write(page, name, 44, y + 26)
        cv2.rectangle(page, (160, y), (580, y + 40), INK, 1)
    for i, name in enumerate(("Item", "Pieces", "Weight")):
        write(page, name, (52, 350, 470)[i], 482)
    for i in range(6):
        cv2.line(page, (40, 455 + 42 * i), (580, 455 + 42 * i), INK, 1)
    for x in (40, 335, 455, 580):
        cv2.line(page, (x, 455), (x, 665), INK, 1)
    write(page, "Received in good condition", 44, 712, 0.55)
    cv2.rectangle(page, (330, 690), (354, 714), INK, 1)
    write(page, "Signature", 44, 790)
    cv2.line(page, (160, 792), (580, 792), INK, 1)
    for i, width in enumerate(np.random.default_rng(3).integers(1, 5, 60)):       # a bar code
        cv2.rectangle(page, (400 + 3 * i, 815), (400 + 3 * i + int(width) - 2, 850), INK, -1)
    write(page, "Page 1 of 1", 44, 845, 0.45)
    return page


empty = form()
filled = empty.copy()
script = cv2.FONT_HERSHEY_SCRIPT_COMPLEX
for i, text in enumerate(("Anna Winter", "Park Lane 12", "Greenfield", "48 201 77", "12 May")):
    write(filled, text, 175, 180 + 58 * i, 0.9, PEN, 1, script)
for i, row in enumerate((("Cookie boxes", "24", "9.6 kg"), ("Coffee cups", "12", "4.2 kg"), ("Paper bags", "300", "3.1 kg"))):
    for x, text in zip((52, 370, 465), row):
        write(filled, text, x, 525 + 42 * i, 0.75, PEN, 1, script)
write(filled, "A. Winter", 260, 782, 1.2, PEN, 2, script)
cv2.line(filled, (333, 700), (341, 710), PEN, 3, cv2.LINE_AA)
cv2.line(filled, (341, 710), (356, 688), PEN, 3, cv2.LINE_AA)

# --- 1. Make the photo: tilted paper on a brown desk, a shadow and noise ----------------------------------------------------
corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
in_photo = np.float32([[455, 90], [945, 215], [790, 850], [165, 610]])
true_H = cv2.getPerspectiveTransform(corners, in_photo)
random = np.random.default_rng(8)
photo = np.full((900, 1200, 3), (58, 84, 118), np.uint8)
paper = cv2.warpPerspective(np.full((H, W), 255, np.uint8), true_H, (1200, 900), flags=cv2.INTER_AREA)[..., None] / 255
photo = photo * (1 - paper) + cv2.warpPerspective(filled, true_H, (1200, 900), flags=cv2.INTER_AREA) * paper
shadow = cv2.GaussianBlur(cv2.fillPoly(np.ones((900, 1200), np.float32), [np.int32([[620, 0], [1200, 0], [1200, 900], [380, 900]])], 0.5),
                          (0, 0), 45)
photo = np.clip(photo * shadow[..., None] + random.normal(0, 7, photo.shape), 0, 255).astype(np.uint8)

# --- 2. Find the pairs between the empty form and the photo -------------------------------------------------------------------
orb = cv2.ORB_create(3000, fastThreshold=8)
k1, d1 = orb.detectAndCompute(cv2.cvtColor(empty, cv2.COLOR_BGR2GRAY), None)
k2, d2 = orb.detectAndCompute(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), None)
good = [m for m, n in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2) if m.distance < 0.8 * n.distance]
p1 = np.float32([k1[m.queryIdx].pt for m in good])
p2 = np.float32([k2[m.trainIdx].pt for m in good])
found, agree = cv2.findHomography(p1, p2, cv2.RANSAC, 3)

# --- 3. Go backwards: pull the photo flat --------------------------------------------------------------------------------------
flat = cv2.warpPerspective(photo, np.linalg.inv(found), (W, H))
error = np.linalg.norm(cv2.perspectiveTransform(corners[None], found)[0] - in_photo, axis=1)
print("pairs:", len(good), " agree:", int(agree.sum()))
print("largest error at the four corners:", round(float(error.max()), 2), "pixels")

if __name__ == "__main__":
    cv2.imwrite(str(DATA / "form_photo.jpg"), photo)
    cv2.imwrite(str(DATA / "form_flat.jpg"), flat)
    print("saved data/form_photo.jpg and data/form_flat.jpg")
