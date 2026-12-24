"""Ask a thermal image simple questions.

What it does : reads the temperatures of a real cup of tea (one number for every pixel, in degrees Celsius),
               and marks the hot tea with a single comparison
What it needs: numpy and opencv-python
What to expect: about 57 degrees below and 29 degrees above, and a mask with 4,802 pixels
Run          : python code/cup_temperature.py
"""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
celsius = np.load(DATA / "cup_celsius.npy").astype(float)
print("size:", celsius.shape, " coldest:", round(celsius.min(), 1), " warmest:", round(celsius.max(), 1))
print("lower part of the cup:", round(float(np.median(celsius[185:225, 78:106])), 1))
print("upper part of the cup:", round(float(np.median(celsius[140:160, 78:106])), 1))

hot = celsius > 40                          # the whole "detector": one comparison
print("pixels of hot tea:", int(hot.sum()))

picture = np.clip((celsius - 24) / 38 * 255, 0, 255).astype(np.uint8)
picture = cv2.applyColorMap(picture, cv2.COLORMAP_INFERNO)
picture[hot] = (0.4 * picture[hot] + 0.6 * np.array([63, 210, 255])).astype(np.uint8)
cv2.imwrite(str(DATA / "hot_tea.png"), cv2.resize(picture, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
print("saved data/hot_tea.png")

# Wien's law: how long are the waves that a warm thing sends out most strongly?
for name, kelvin in [("sun", 5800), ("skin", 33 + 273), ("hot tea", 57 + 273)]:
    print(f"{name:8s} {2898 / kelvin:5.2f} millionths of a metre")
