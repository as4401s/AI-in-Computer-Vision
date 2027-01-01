"""Two tests with a real barcode reader: how much blur is allowed, and what happens when a strip is missing?

1. Blur. The belt moves while the camera takes its picture. We smear 60 labels across the bars, and along the bars.
2. A cut. We take a strip of 2 mm out of 60 barcodes and out of 60 QR codes.

How to run it:   python blur_and_cuts.py        (about one minute)
What you should see: across the bars, a cliff between 0.5 and 0.75 mm. Along the bars, everything is read.
                     With a cut of 2 mm, almost no barcode works, but every QR code.
"""
import cv2
import numpy as np
import zxingcpp

from labels import code_picture, make_label, read

LABELS = 60
PIXELS_PER_MM = 5                                     # what the camera above the belt sees


def photo(label, rng, blur_mm, across):
    """A camera picture of the label: smaller, smeared by the movement, a little soft, with noise."""
    picture = cv2.resize(label, None, fx=PIXELS_PER_MM / 8, fy=PIXELS_PER_MM / 8, interpolation=cv2.INTER_AREA).astype(np.float32)
    picture = 38 + picture * 172 / 255
    length = blur_mm * PIXELS_PER_MM
    size = int(2 * np.ceil(length / 2) + 3)
    smear = np.zeros(size)
    for s in np.linspace(-0.5, 0.5, 201):             # a row of points: where the label was during the picture
        x = size // 2 + length * s
        i = int(np.floor(x))
        smear[min(i, size - 1)] += 1 - (x - i)
        smear[min(i + 1, size - 1)] += x - i
    smear /= smear.sum()
    row, column = (smear, np.ones(1)) if across else (np.ones(1), smear)
    picture = cv2.sepFilter2D(picture, -1, row, column)
    picture = cv2.GaussianBlur(picture, (0, 0), rng.uniform(0.6, 1.1))
    return np.clip(picture + rng.normal(0, 5, picture.shape), 0, 255).astype(np.uint8)


def blur_test():
    """Counts how many barcodes are read for every amount of blur."""
    for across, name in ((True, "across the bars"), (False, "along the bars ")):
        for blur_mm in (0, 0.25, 0.5, 0.75, 1, 2.5, 10):
            good = 0
            for i in range(LABELS):
                rng = np.random.default_rng(i)
                label, info = make_label(rng)
                good += read(photo(label, rng, blur_mm, across)).get("Code 128") == info["id"]
            print(f"{name}  blur {blur_mm:5.2f} mm: {good:2d} of {LABELS} barcodes are read ({good / LABELS:.0%})")


def cut_test(width_mm=2):
    """Takes a strip out of a barcode and out of a QR code with many spare words (level H)."""
    good = {"barcode": 0, "QR code": 0}
    for i in range(LABELS):
        rng = np.random.default_rng(i)
        text = "WB" + "".join(str(v) for v in rng.integers(0, 10, 16))
        qr = code_picture(text, zxingcpp.BarcodeFormat.QRCode, ec_level="H")
        k = 320 // qr.shape[0]
        pictures = {"QR code": np.kron(qr, np.ones((k, k), np.uint8)),
                    "barcode": np.kron(code_picture(text, zxingcpp.BarcodeFormat.Code128)[:1], np.ones((320, 4), np.uint8))}
        for name, picture in pictures.items():
            x = int(rng.uniform(0.35, 0.6) * picture.shape[1])
            picture[:, x:x + width_mm * 8] = 255        # the strip is gone
            picture = cv2.copyMakeBorder(picture, 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
            picture = cv2.resize(cv2.GaussianBlur(picture, (0, 0), 1.2), None, fx=0.625, fy=0.625, interpolation=cv2.INTER_AREA)
            picture = np.clip(38 + picture * 0.67 + rng.normal(0, 5, picture.shape), 0, 255).astype(np.uint8)
            good[name] += text in read(picture).values()
    for name, n in good.items():
        print(f"a cut of {width_mm} mm: {n:2d} of {LABELS} times, the {name} still works")


if __name__ == "__main__":
    blur_test()
    cut_test()
