"""From many shadows to a slice of the body, and then to grey values that we can look at.

What it does : reads one real CT slice, calculates its shadows from 4, 18 and 180 directions, puts the slice
               together again, and opens two grey windows (soft tissue and bone)
What it needs: numpy, opencv-python, pydicom and scikit-image (the slice is a test file that comes with pydicom)
What to expect: with more directions the error gets much smaller; the two windows show different things
Run          : python code/ct_slice.py
"""
from pathlib import Path

import cv2
import numpy as np
import pydicom
from pydicom.data import get_testdata_file
from skimage.transform import iradon, radon

DATA = Path(__file__).resolve().parent.parent / "data"

# --- 1. How many X-rays come through? I = I0 x e^(-mu x) ------------------------------------------------------------
print("10 cm of soft tissue:", round(100 * float(np.exp(-0.2 * 10))), "% of the rays come through")

# --- 2. A real slice. Stored number x slope + intercept = Hounsfield units (water is 0, air is -1000) ---------------
scan = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
hu = scan.pixel_array * float(scan.RescaleSlope) + float(scan.RescaleIntercept)
print("slice:", hu.shape, " from", int(hu.min()), "to", int(hu.max()), "Hounsfield units")

# --- 3. Shadows from many sides, and back again ------------------------------------------------------------------------
rows, cols = np.indices(hu.shape) - 63.5
body = np.where(np.hypot(rows, cols) < 62, np.clip(hu, -1000, None) + 1000, 0)     # a round piece; air is 0 now
results = [body]
for n in (4, 18, 180):
    angles = np.linspace(0, 180, n, endpoint=False)
    shadows = radon(body, angles)                               # one column = one shadow
    slice_again = iradon(shadows, angles, filter_name="ramp")
    error = np.abs(slice_again - body)[np.hypot(rows, cols) < 60].mean()
    print(f"{n:3d} shadows: mean error {error:.0f} units")
    results.append(slice_again)


# --- 4. A window: choose the middle and the width, and use all grey values for this part ----------------------------------
def window(units, middle, width):
    """Everything below the window becomes black, everything above it becomes white."""
    return np.clip((units - (middle - width / 2)) / width, 0, 1)


print("soft tissue window: from", 50 - 200, "to", 50 + 200, " bone window: from", 400 - 900, "to", 400 + 900)
views = [window(r - 1000, 50, 400) for r in results] + [window(hu, 400, 1800)]
picture = np.hstack([cv2.resize((v * 255).astype(np.uint8), (384, 384), interpolation=cv2.INTER_CUBIC) for v in views])
cv2.imwrite(str(DATA / "ct_slice.png"), picture)
print("saved data/ct_slice.png (original, 4, 18 and 180 shadows, bone window)")
