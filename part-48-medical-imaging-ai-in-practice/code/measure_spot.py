"""The third job: measure. How big is a round spot in a kidney?

The CT has 16 slices, 4 millimetres apart. The spot is darker than the kidney and brighter than the fat around it.
In every slice, we keep the points with the right brightness, near the middle of the spot. Then we add all of them.

How to run it:   pip install scipy
                 python measure_spot.py
What you should see: the area in every slice, and the volume in millilitres.
"""
import os

import numpy as np
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
data = np.load(os.path.join(HERE, "..", "data", "kidney.npz"))
ct, pixel_mm, slice_mm, middle = data["ct"].astype(float), float(data["pixel_mm"]), float(data["slice_mm"]), data["middle"]
disc = np.hypot(*np.mgrid[-4:5, -4:5]) <= 4.3

volume = 0
for number, picture in enumerate(ct):
    smooth = ndimage.gaussian_filter(picture, 1.3)
    spot = (smooth > -35) & (smooth < 48)           # Hounsfield units: fat is about -100, water is 0, this kidney is above 100
    spot = ndimage.binary_opening(spot, disc)
    label, n = ndimage.label(spot)
    near = [i for i in range(1, n + 1) if np.hypot(*(np.array(ndimage.center_of_mass(label == i)) - middle)) < 16]
    if not near:
        continue
    area = max((label == i).sum() for i in near) * pixel_mm ** 2 / 100
    volume += area * slice_mm / 10
    print(f"slice {number + 1:2d}: {area:5.2f} square centimetres, together {volume:5.1f} millilitres")
