"""
An invisible mark inside the pixels   (Video 55)

What it does:  adds a secret pattern to a picture: every block of 4 x 4 pixels gets a tiny bit brighter or darker, as a secret key says.
               Nobody sees it. But if you know the key, you can look for it: you compare the picture with the pattern and add everything up.
               Then we save the picture as a small JPEG, make it smaller, and cut a piece out. Is the mark still there?
What it needs: opencv-python, numpy.
Run:           python watermark.py
What you see:  a score for every test. Without the mark, the score is nearly always between -3 and 3. Real systems are much cleverer.
"""
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEY, STRONG, BLOCK = 2027, 2, 4


def pattern(h, w, key=KEY):
    small = np.random.default_rng(key).integers(0, 2, (h // BLOCK + 1, w // BLOCK + 1)) * 2 - 1
    return np.kron(small, np.ones((BLOCK, BLOCK)))[:h, :w]


def put_in(picture, strong=STRONG):
    return np.clip(picture + strong * pattern(*picture.shape[:2])[..., None], 0, 255).round().astype(np.uint8)


def score(picture, key=KEY, shift=(0, 0), full=None):
    """How much does this picture look like the secret pattern? (in units of chance)"""
    g = picture.astype(np.float64).mean(2)
    g = g - cv2.GaussianBlur(g, (0, 0), 3)                      # only the fine details
    h, w = g.shape
    p = pattern(*(full or (h, w)), key)[shift[0]:shift[0] + h, shift[1]:shift[1] + w]
    b = lambda a: a[:h // BLOCK * BLOCK, :w // BLOCK * BLOCK].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean((1, 3))
    g, p = np.clip(b(g), -6, 6), b(p)
    return float((g * p).sum() / np.sqrt((g ** 2).sum()))


def main():
    photo = cv2.imread(os.path.join(HERE, "..", "data", "parking.jpg"))
    marked = put_in(photo)
    print(f"the biggest change: {np.abs(marked.astype(int) - photo).max()} of 255 grey levels")
    print(f"without the mark:        {score(photo):6.1f}")
    print(f"with the mark:           {score(marked):6.1f}")
    print(f"with the wrong key:      {score(marked, key=1):6.1f}")
    for quality in (90, 70, 50, 30):
        again = cv2.imdecode(cv2.imencode(".jpg", marked, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], 1)
        print(f"saved as JPEG, {quality} %:     {score(again):6.1f}")
    h, w = marked.shape[:2]
    small = cv2.resize(cv2.resize(marked, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_CUBIC)
    print(f"half as big, and back:   {score(small):6.1f}")
    y, x = h // 4 // BLOCK * BLOCK, w // 4 // BLOCK * BLOCK
    print(f"only the middle part:    {score(marked[y:y + h // 2, x:x + w // 2], shift=(y, x), full=(h, w)):6.1f}")
    print(f"strongly blurred:        {score(cv2.GaussianBlur(marked, (0, 0), 5)):6.1f}")


if __name__ == "__main__":
    main()
