"""test_photos.py : the test photos. None of them was in the training. Numbers from 0 to 1, colours in the order blue, green, red (as in OpenCV)."""
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
NAMES = "cat", "coffee", "rocket", "painting"


def photo(name):
    return cv2.imread(str(DATA / f"{name}.png")).astype(np.float32) / 255


def save(name, *pictures):
    """Saves some pictures side by side."""
    (DATA / "out").mkdir(exist_ok=True)
    cv2.imwrite(str(DATA / "out" / name), (np.hstack(pictures).clip(0, 1) * 255).round().astype(np.uint8))
