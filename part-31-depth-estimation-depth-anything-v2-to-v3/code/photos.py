"""photos.py : the photos of this part, and the real distances to every point.

The photos are from the DIODE data set (MIT licence). A laser scanner stood
at the same place as the camera and measured the distance to every pixel.
So we can check what a network says. See data/README.md.
"""
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
NAMES = ["desk", "hall", "plant", "picture", "lamp"]

# The camera of DIODE: two focal lengths and the middle of the picture, in pixels.
FX, FY, CX, CY = 886.81, 927.06, 512.0, 384.0


def photo(name):
    """The colour photo, as red, green and blue numbers."""
    return cv2.imread(str(DATA / "photos" / f"{name}.jpg"))[..., ::-1].copy()


def laser(name):
    """The true depth in metres. 0 means: the laser got no answer here."""
    return cv2.imread(str(DATA / "photos" / f"{name}_laser.png"), -1) / 1000.0


def colours(values):
    """A picture of numbers: near things are bright, far things are dark."""
    low, high = np.percentile(values, [1, 99])
    grey = np.clip((values - low) / (high - low), 0, 1)
    return cv2.applyColorMap((255 * grey).astype(np.uint8), cv2.COLORMAP_INFERNO)
