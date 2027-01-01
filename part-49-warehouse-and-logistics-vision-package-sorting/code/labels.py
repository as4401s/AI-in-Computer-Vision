"""Parcel labels with invented names, a barcode (Code 128) and a Data Matrix code. Used by the other scripts.

A label is 100 x 150 mm big, and we draw it with 8 pixels per millimetre. The thinnest bar is 0.5 mm wide.

How to run it:   python labels.py          (draws one label into ../data/out/label.png and reads it again)
"""
import os

import cv2
import numpy as np
import zxingcpp
from PIL import Image, ImageDraw, ImageFont

PIXELS_PER_MM = 8
NAMES = ["Winston Cat", "Mia Lantern", "Omar Field", "Lena Brook", "Paul Stone", "Ella Rivers", "Noah Hill", "Sofia Marsh", "Tom Baker", "Ida North"]
STREETS = ["Lantern Street", "Harbour Road", "Willow Lane", "Station Road", "Mill Street", "Garden Way", "Bridge Street", "Park Lane"]
CITIES = {"10437": "Catbridge", "20849": "Northfield", "31762": "Millbrook", "45190": "Seaford",
          "56028": "Oakham", "68315": "Westhaven", "74906": "Lakeside", "83541": "Riverton"}
CHUTES = {code: "ABCDEFGH"[i] + str(i * 7 % 9 + 1) for i, code in enumerate(CITIES)}


def font(size, bold=True):
    """A font that comes with matplotlib-like installations (DejaVu). Pillow's own font is the plan B."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for folder in ("", "/usr/share/fonts/truetype/dejavu/"):
        try:
            return ImageFont.truetype(folder + name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def code_picture(text, kind, **options):
    """The black and white pattern of a code: one pixel for the smallest step."""
    return np.asarray(zxingcpp.write_barcode_to_image(zxingcpp.create_barcode(text, kind, **options), scale=1, add_quiet_zones=False))


def make_label(rng):
    """Draws one label. Gives back the picture (1200 x 800, grey) and a dictionary with everything that is written on it."""
    mm = PIXELS_PER_MM
    zip_code = list(CITIES)[rng.integers(len(CITIES))]
    info = dict(id="WB" + "".join(str(v) for v in rng.integers(0, 10, 16)), name=NAMES[rng.integers(10)],
                street=STREETS[rng.integers(8)] + " " + str(rng.integers(1, 99)), zip=zip_code, city=CITIES[zip_code], chute=CHUTES[zip_code])
    image = Image.new("L", (100 * mm, 150 * mm), 255)
    pen = ImageDraw.Draw(image)
    pen.rectangle((2 * mm, 2 * mm, 98 * mm - 1, 148 * mm - 1), outline=0, width=4)
    pen.text((6 * mm, 5 * mm), "WHISKER PARCEL", font=font(38), fill=0)
    pen.text((6 * mm, 11 * mm), "From: Purr & Paper Books, Quill Lane 3, 10437 Catbridge", font=font(19, False), fill=0)
    pen.line((2 * mm, 16 * mm, 98 * mm, 16 * mm), fill=0, width=4)
    pen.text((6 * mm, 18 * mm), "TO", font=font(24), fill=0)
    for i, line in enumerate((info["name"], info["street"], info["zip"] + " " + info["city"])):
        pen.text((6 * mm, (22 + i * 7.2) * mm), line, font=font(46 if i < 2 else 54), fill=0)
    pen.line((2 * mm, 47 * mm, 98 * mm, 47 * mm), fill=0, width=4)
    pen.text((6 * mm, 49 * mm), info["chute"], font=font(150), fill=0)
    label = np.array(image)

    # the Data Matrix on the right: every small square is 1.5 mm
    small = code_picture(info["id"], zxingcpp.BarcodeFormat.DataMatrix, force_square=True)
    square = np.kron(small, np.ones((12, 12), np.uint8))
    label[51 * mm:51 * mm + square.shape[0], 95 * mm - square.shape[1]:95 * mm] = square
    # the barcode: the thinnest bar is 4 pixels, so 0.5 mm
    bars = np.kron(code_picture(info["id"], zxingcpp.BarcodeFormat.Code128)[:1], np.ones((1, 4), np.uint8))
    left = (100 * mm - bars.shape[1]) // 2
    label[74 * mm:123 * mm, 3 * mm:97 * mm] = 255
    label[76 * mm:120 * mm, left:left + bars.shape[1]] = bars

    image = Image.fromarray(label)
    pen = ImageDraw.Draw(image)
    number = " ".join([info["id"][:2]] + [info["id"][i:i + 4] for i in range(2, 18, 4)])
    pen.text((50 * mm, 125 * mm), number, font=font(34), fill=0, anchor="mm")
    pen.line((2 * mm, 130 * mm, 98 * mm, 130 * mm), fill=0, width=4)
    pen.text((6 * mm, 133 * mm), f"{rng.integers(3, 190) / 10:.1f} kg", font=font(44), fill=0)
    pen.text((94 * mm, 137 * mm), "1 / 1", font=font(44), fill=0, anchor="rm")
    return np.array(image), info


def read(picture):
    """Every code that the reader finds: {kind of code: text}."""
    return {str(code.format): code.text for code in zxingcpp.read_barcodes(picture)}


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "out")
    os.makedirs(out, exist_ok=True)
    label, info = make_label(np.random.default_rng(3))
    cv2.imwrite(os.path.join(out, "label.png"), label)
    print("written on it:", info)
    print("read again:   ", read(label))
