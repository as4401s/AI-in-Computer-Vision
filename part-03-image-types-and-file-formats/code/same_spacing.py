"""Work with a volume: read the affine, and give every voxel the same size.

What it does : opens a head scan in the NIfTI format, finds where one voxel lies in the body,
               and calculates a new volume in which all voxels are small cubes;
               then it does the same with a label map, once in the right and once in the wrong way
What it needs: NumPy, SciPy and nibabel (pip install numpy scipy nibabel)
What to expect: 32 thick slices become 72 thin ones, and the average of label 1 and label 3
               invents a label 2 that was never there
Run          : python code/same_spacing.py
               python code/same_spacing.py my_scan.nii.gz --spacing 1
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import zoom

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("scan", nargs="?", default=HERE.parent / "data" / "head_thick.nii.gz")
ap.add_argument("--spacing", type=float, default=2.0, help="the new size of a voxel in millimetres")
args = ap.parse_args()

# 1. Open the file. The numbers and the map come together.
scan = nib.load(args.scan)
volume = scan.get_fdata(dtype=np.float32)
size = np.array(scan.header.get_zooms()[:3])
print("shape  :", volume.shape)
print("spacing:", " x ".join(f"{s:.2f}" for s in size), "mm")
print("affine :")
print(np.array2string(scan.affine, precision=2, suppress_small=True))

# 2. Where in the body is voxel 50, 50, 10? Multiply its address by the affine.
x, y, z, _ = scan.affine @ [50, 50, 10, 1]
print(f"\nvoxel [50, 50, 10] lies at x = {x:.1f}, y = {y:.1f}, z = {z:.1f} mm")
print(f"that is {abs(x):.1f} mm to the {'right' if x > 0 else 'left'} of the middle")

# 3. Resample: between two slices, we calculate the values that are missing (order=1: a straight line).
cubes = zoom(volume, size / args.spacing, order=1)
print(f"\nnew shape with {args.spacing:g} mm cubes: {cubes.shape}")
print(f"voxels: {volume.size:,} before, {cubes.size:,} after")

# 4. A label map holds names, not amounts: 1 is the liver, 2 is the spleen, 3 is the kidney.
labels = np.array([1, 1, 3, 3], np.float32)
wrong = zoom(labels, 3, order=1).round().astype(int)      # the average between 1 and 3
right = zoom(labels, 3, order=0).astype(int)              # the nearest value
print("\nlabels                 :", labels.astype(int))
print("average (wrong)        :", wrong, "<- a spleen that was never there" if 2 in wrong else "")
print("nearest value (correct):", right)
