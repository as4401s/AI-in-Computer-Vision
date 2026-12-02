"""
dicom_to_tensor.py - read a DICOM file, turn the stored numbers into Hounsfield units, apply a
window, and build a tensor a network can read.

What it does
    1. Opens a CT slice (the small test file that ships with pydicom, or your own .dcm file).
    2. Prints the DICOM hierarchy identifiers (patient, study, series, instance) and the tags that
       matter for a model: modality, rows, columns, bit depth, pixel spacing, rescale slope and intercept.
    3. Converts the stored numbers to Hounsfield units: HU = slope x stored + intercept.
    4. Applies a soft-tissue window (level 50, width 400) and a lung window (level -500, width 1,500).
    5. Builds the tensor: clip to the window, scale to 0..1, shape [1, H, W] (a [1, D, H, W] volume is
       the same idea with one more axis).
    6. Shows a simple de-identification step on a copy (an illustration, not a full privacy tool).

What it needs
    Python 3.9 or newer, NumPy and pydicom (pip install numpy pydicom). PyTorch is optional: if it is
    installed, the tensor is also printed as a torch tensor.

What to expect
    Plain text. The expected output is in the part README.

Use your own scan
    python dicom_to_tensor.py --file path/to/slice.dcm
    (only open files you are allowed to use; remove names and IDs before sharing any scan)
"""

import argparse
import copy
import os

import numpy as np
import pydicom
from pydicom.data import get_testdata_file


def tag_text(ds, group, element):
    """Return '(gggg,eeee) Name = value' for one tag, or a note when the file does not have it."""
    key = (group, element)
    if key not in ds:
        return f"({group:04X},{element:04X}) not in this file"
    el = ds[key]
    value = el.value if el.VR != "OB" and el.VR != "OW" else f"<{len(el.value):,} bytes>"
    return f"({group:04X},{element:04X}) {el.name} = {value}"


def apply_window(hu, level, width):
    """Linear window: HU below level - width/2 become 0, HU above level + width/2 become 255."""
    lo = level - width / 2.0
    return np.clip((hu - lo) / width, 0.0, 1.0) * 255.0


def deidentify_copy(ds):
    """Return a copy of ds with the obvious identity fields blanked and private tags removed.

    This only illustrates the idea. A real project follows the official DICOM de-identification profile
    (DICOM PS3.15, Basic Application Level Confidentiality Profile) and also checks the picture itself.
    """
    out = copy.deepcopy(ds)
    for keyword in ("PatientName", "PatientID", "PatientBirthDate", "PatientSex", "InstitutionName",
                    "ReferringPhysicianName", "AccessionNumber"):
        if keyword in out:
            setattr(out, keyword, "")        # blank the value but keep the tag, so readers still work
    out.remove_private_tags()                # vendor-specific tags can hide extra information
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--file", help="path to a .dcm file (default: CT_small.dcm from pydicom's test files)")
    args = parser.parse_args()

    # 1. Open the file ---------------------------------------------------------------------------
    path = args.file or get_testdata_file("CT_small.dcm")
    ds = pydicom.dcmread(path)
    file_bytes = os.path.getsize(path)
    print(f"1. File: {os.path.basename(path)}, {file_bytes:,} bytes, pydicom {pydicom.__version__}")

    # 2. The hierarchy and the tags --------------------------------------------------------------
    print("\n2. The four levels and the tags that matter")
    for label, keyword in (("Patient", "PatientID"), ("Study", "StudyInstanceUID"),
                           ("Series", "SeriesInstanceUID"), ("Instance", "SOPInstanceUID")):
        print(f"   {label:<8} {keyword} = {getattr(ds, keyword, 'not in this file')}")
    for group, element in ((0x0008, 0x0060), (0x0028, 0x0010), (0x0028, 0x0011), (0x0028, 0x0100),
                           (0x0028, 0x0101), (0x0028, 0x0103), (0x0028, 0x0030), (0x0018, 0x0050),
                           (0x0028, 0x1052), (0x0028, 0x1053), (0x7FE0, 0x0010)):
        print("   " + tag_text(ds, group, element))
    pixels_stored = ds.pixel_array                   # the stored numbers, decoded
    pixel_bytes = pixels_stored.nbytes
    print(f"   pixel data = {pixel_bytes:,} bytes; everything else in the file = {file_bytes - pixel_bytes:,} bytes "
          f"({100 * (file_bytes - pixel_bytes) / file_bytes:.0f} percent)")

    # 3. Stored numbers -> Hounsfield units -----------------------------------------------------
    slope = float(getattr(ds, "RescaleSlope", 1.0))           # default 1 when the file has no rescale tags
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = pixels_stored.astype(np.float32) * slope + intercept
    print("\n3. Stored numbers to Hounsfield units: HU = slope x stored + intercept")
    print(f"   stored {pixels_stored.dtype}: {pixels_stored.min()} to {pixels_stored.max()}")
    print(f"   slope {slope:g}, intercept {intercept:g} -> HU from {hu.min():.0f} to {hu.max():.0f}")
    print(f"   one example: stored {int(pixels_stored[64, 64])} -> {hu[64, 64]:.0f} HU")
    print(f"   if the intercept is forgotten the same pixel reads {float(pixels_stored[64, 64]) * slope:.0f} HU")
    # How many grey levels does this slice really use, and what would an 8-bit copy keep?
    soft = (hu > 0) & (hu < 80)                       # pixels in the soft-tissue range, 0 to 80 HU
    print(f"   different stored values in the slice: {len(np.unique(pixels_stored)):,}")
    print(f"   soft-tissue pixels (0 to 80 HU): {int(soft.sum()):,}, using {len(np.unique(pixels_stored[soft]))} different stored values")
    print(f"   squeezed to 8 bits (divide by 16, drop the rest) they would use {len(np.unique(pixels_stored[soft] // 16))}")

    # 4. Windows ---------------------------------------------------------------------------------
    print("\n4. Windows (level, width) -> grey values 0..255")
    for name, level, width in (("soft tissue", 50, 400), ("lung (demo setting)", -500, 1500)):
        grey = apply_window(hu, level, width)
        share_black = 100 * np.mean(grey == 0)
        share_white = 100 * np.mean(grey == 255)
        print(f"   {name:<20} level {level:>5}, width {width:>5}: shows {level - width / 2:.0f} to {level + width / 2:.0f} HU; "
              f"{share_black:.0f} percent black, {share_white:.0f} percent white")

    # 5. The tensor -------------------------------------------------------------------------------
    lo, hi = -150.0, 250.0                                    # the soft-tissue window as clip limits
    scaled = (np.clip(hu, lo, hi) - lo) / (hi - lo)           # clip to the window, then scale to 0..1
    tensor = scaled[None, :, :].astype(np.float32)            # add the channel axis: [1, H, W]
    print("\n5. The tensor")
    print(f"   clip to [{lo:.0f}, {hi:.0f}] HU, scale to 0..1, add a channel axis")
    print(f"   shape {list(tensor.shape)}, dtype {tensor.dtype}, min {tensor.min():.3f}, max {tensor.max():.3f}, mean {tensor.mean():.3f}")
    print(f"   {tensor.size:,} numbers = {tensor.nbytes:,} bytes")
    try:
        import torch
        t = torch.from_numpy(tensor)
        print(f"   as a torch tensor: shape {tuple(t.shape)}, dtype {t.dtype}")
    except ImportError:
        print("   (PyTorch is not installed: install it to see the torch tensor)")

    # 6. De-identification (illustration) -----------------------------------------------------------
    clean = deidentify_copy(ds)
    print("\n6. A de-identified copy (illustration only)")
    print(f"   PatientName before: {ds.get('PatientName', '')!s:<28} after: '{clean.get('PatientName', '')}'")
    print(f"   PatientID   before: {ds.get('PatientID', '')!s:<28} after: '{clean.get('PatientID', '')}'")
    print("   real projects follow DICOM PS3.15 and check the picture itself for burned-in text")


if __name__ == "__main__":
    main()
