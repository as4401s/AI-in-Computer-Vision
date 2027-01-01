"""Reads every code on a parcel label.

How to run it:   python read_label.py            (or: python read_label.py my_own_picture.jpg)
What you should see: two codes, a Data Matrix and a Code 128, with the same number, and where they are in the picture.
"""
import os
import sys

import cv2
import zxingcpp

HERE = os.path.dirname(os.path.abspath(__file__))
parcel = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "parcel.jpg")

picture = cv2.imread(parcel)
for code in zxingcpp.read_barcodes(picture):         # every kind of code, in every direction
    print(code.format, code.text)
    print(code.position)
