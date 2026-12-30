"""metrics.py : how close is a picture to the true one?

  psnr     compares pixel by pixel. More is better, 10 more means: the squared mistake is 10 times smaller
  ssim     compares small windows: the brightness, the contrast, and the pattern. 1 is perfect

A third one, LPIPS, asks a trained network if two pictures look the same. We use it in super_resolution.py.

What it needs:   numpy, opencv-python
"""
import cv2
import numpy as np


def psnr(true, picture, largest=1.):
    mistake = np.mean((np.clip(picture, 0, largest) - true) ** 2)
    return 10 * np.log10(largest ** 2 / mistake)


def ssim(true, picture, largest=1.):
    x, y = (cv2.cvtColor(p.astype(np.float32), cv2.COLOR_BGR2GRAY) if p.ndim == 3 else p for p in (true, np.clip(picture, 0, largest)))
    x, y = x.astype(np.float64), y.astype(np.float64)
    window = lambda z: cv2.GaussianBlur(z, (11, 11), 1.5)
    mx, my = window(x), window(y)
    vx, vy, both = window(x * x) - mx * mx, window(y * y) - my * my, window(x * y) - mx * my
    a, b = (.01 * largest) ** 2, (.03 * largest) ** 2
    return np.mean((2 * mx * my + a) * (2 * both + b) / ((mx ** 2 + my ** 2 + a) * (vx + vy + b)))
