"""Open a real hospital scan, read its papers, and turn it into a tensor.

What it does : reads a DICOM file, prints the important tags, turns the stored numbers into
               Hounsfield units, opens a grey window, and makes a tensor for a network
What it needs: NumPy, pydicom and PyTorch (pip install numpy pydicom torch)
What to expect: 128 x 128 pixels, intercept -1024, and a tensor with the shape [1, 1, 128, 128]
Run          : python code/read_dicom.py
               python code/read_dicom.py my_scan.dcm --level 40 --width 80      (your own file)

Without a file name, it uses CT_small.dcm, a real test file that comes with pydicom.
"""
import argparse

import numpy as np
import pydicom
import torch
from pydicom.data import get_testdata_file

ap = argparse.ArgumentParser()
ap.add_argument("file", nargs="?", help="a DICOM file; without it, the test file of pydicom is used")
ap.add_argument("--level", type=float, default=50, help="middle of the grey window")
ap.add_argument("--width", type=float, default=400, help="width of the grey window")
args = ap.parse_args()

# 1. Open the parcel and read the papers. Every paper is a tag with its own address.
scan = pydicom.dcmread(args.file or get_testdata_file("CT_small.dcm"))
for name in ["PatientName", "Modality", "Rows", "Columns", "PixelSpacing", "SliceThickness",
             "RescaleSlope", "RescaleIntercept"]:
    if name in scan:
        paper = scan[name]
        print(f"{str(paper.tag):13} {paper.name:18} {paper.value}")

# 2. Decode the pixels. These are the stored numbers, not yet the real measurement.
stored = scan.pixel_array.astype(np.float32)
print(f"\nstored numbers  : {stored.min():.0f} to {stored.max():.0f}")

# 3. Multiply by the slope, and add the intercept: now we have Hounsfield units, and water is 0.
hu = stored * float(scan.get("RescaleSlope", 1)) + float(scan.get("RescaleIntercept", 0))
print(f"Hounsfield units: {hu.min():.0f} to {hu.max():.0f}")

# 4. Open a window: everything below becomes the lowest value, everything above the highest one.
low, high = args.level - args.width / 2, args.level + args.width / 2
grey = (np.clip(hu, low, high) - low) / (high - low)
print(f"window          : {low:.0f} to {high:.0f}, now between {grey.min():.0f} and {grey.max():.0f}")

# 5. Add the channel and the batch: a network wants [batch, channel, height, width].
tensor = torch.from_numpy(grey)[None, None]
print(f"tensor          : {list(tensor.shape)}, {tensor.dtype}")
