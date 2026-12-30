"""breaking.py : how a good picture gets broken. All pictures are numbers from 0 to 1.

  blur     every pixel becomes a mean of its neighbours (a shaking camera, a lens out of focus)
  noise    a small random number on every pixel (little light, or a low dose)
  small    fewer pixels (a cheap camera, or something far away)
  squeeze  JPEG compression with a low quality

We need this for the training: we take a good picture, and break it ourselves. Then we know the right answer.

What it needs:   numpy, opencv-python
"""
import cv2
import numpy as np


def blur(picture, size):
    return cv2.GaussianBlur(picture, (0, 0), size)


def noise(picture, how_much, rng):
    """how_much: the usual size of the noise, on a scale from 0 to 255."""
    return picture + rng.normal(0, how_much / 255, picture.shape).astype(np.float32)


def small(picture, times):
    h, w = picture.shape[:2]
    return cv2.resize(picture, (w // times, h // times), interpolation=cv2.INTER_AREA)


def squeeze(picture, quality):
    ok, data = cv2.imencode(".jpg", (picture.clip(0, 1) * 255).round().astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(data, cv2.IMREAD_UNCHANGED).astype(np.float32) / 255, len(data)


if __name__ == "__main__":
    line = np.array([0, 0, 9, 0, 0], float)
    print("five pixels      ", line)
    print("the mean of three", np.convolve(line, [1 / 3] * 3, "same"))
    from metrics import psnr
    from test_photos import photo
    p, rng = photo("cat"), np.random.default_rng(0)
    h, w = p.shape[:2]
    print(f"blur             PSNR {psnr(p, blur(p, 3)):.1f}")
    print(f"noise 25         PSNR {psnr(p, noise(p, 25, rng)):.1f}")
    print(f"4 times smaller  PSNR {psnr(p, cv2.resize(small(p, 4), (w, h), interpolation=cv2.INTER_CUBIC)):.1f}")
    x, size = squeeze(p, 8)
    print(f"JPEG, quality 8  PSNR {psnr(p, x):.1f}   {size:,} bytes instead of {p.size:,}")
