"""
nifti_resample.py - read a NIfTI volume, put it in a standard orientation, resample it to equal
voxels, and turn it into a [1, D, H, W] tensor for a 3D network.

What it does
    1. Builds a small simulated CT volume (a stack of the phantom slices from ct_phantom.py), saves it
       as data/phantom_volume.nii.gz the first time, and reads it back with nibabel. Use --file to
       read your own .nii or .nii.gz volume instead.
    2. Prints what the NIfTI header says: size of the header, magic string, voxel size (spacing), the
       affine matrix and the axis codes (which way each array axis points).
    3. Reorients the volume to RAS (x to the right, y to the front, z to the head).
    4. Resamples it to 1 mm voxels with linear interpolation and updates the affine.
    5. Clips and scales the numbers, and builds the tensor [1, D, H, W].
    6. Cuts a patch and counts the parameters of the first 3D convolution layer, Conv3d(1, 8, 3).

What it needs
    Python 3.9 or newer, NumPy, nibabel and SciPy (pip install numpy nibabel scipy).
    PyTorch is optional: if installed, the layer is built and run on the patch.

What to expect
    Plain text. The expected output is in the part README. The volume is a SIMULATION, not a scan.
"""

import argparse
import gzip
import os
import struct

import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

from ct_phantom import make_ct_volume

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(HERE, "..", "data", "phantom_volume.nii.gz")
SPACING_MM = (3.0, 3.0, 5.0)           # voxel size of the simulated volume: x, y, z in millimetres


def raw_vox_offset(path):
    """Read vox_offset (where the pixel numbers start, in bytes) straight from the file.
    It is a 32-bit float stored at byte 108 of the 348-byte header; .nii.gz files are unzipped first."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        header = f.read(348)
    return struct.unpack("<f", header[108:112])[0]          # little-endian float32 (the usual byte order)


def make_phantom_nifti(path):
    """Write the simulated volume to a NIfTI file. The array axes run (x, y, z) and the affine says
    that axis 0 runs towards the patient's left, axis 1 towards the back and axis 2 towards the head
    (an 'LPS' layout, the way DICOM names its axes), so the reorientation step below has something to do."""
    stack = make_ct_volume(size=64, slices=24)                    # [slices, rows, columns] in HU
    vol = np.transpose(stack, (2, 1, 0)).astype(np.int16)         # array order (x, y, z)
    sx, sy, sz = SPACING_MM
    affine = np.array([[-sx, 0, 0, 0.5 * sx * vol.shape[0]],      # minus sign: x grows towards the left
                       [0, -sy, 0, 0.5 * sy * vol.shape[1]],      # minus sign: y grows towards the back
                       [0, 0, sz, -0.5 * sz * vol.shape[2]],
                       [0, 0, 0, 1.0]])
    # The affine maps voxel indices to RAS+ millimetres (x grows to the right). Negative steps in x and y
    # mean the array axes run towards the left and the back: axis codes ('L', 'P', 'S').
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(nib.Nifti1Image(vol, affine), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--file", help="path to your own .nii or .nii.gz (default: the simulated volume)")
    args = parser.parse_args()

    # 1. Read the file ------------------------------------------------------------------------------
    path = args.file or os.path.normpath(DATA_FILE)
    if args.file is None and not os.path.exists(path):
        make_phantom_nifti(path)                                   # build the sample file once
    img = nib.load(path)
    hdr = img.header
    print(f"1. File: {os.path.basename(path)}, nibabel {nib.__version__}")

    # 2. What the header says ----------------------------------------------------------------------
    print("\n2. The NIfTI header")
    magic = bytes(hdr["magic"]).rstrip(b"\0").decode()            # 'n+1': one file holds header and data
    print(f"   header size sizeof_hdr = {int(hdr['sizeof_hdr'])} bytes; magic = {magic}")
    print(f"   data starts at byte vox_offset = {raw_vox_offset(path):.0f} (348 header bytes + 4 bytes that say whether extra information follows)")
    print(f"   shape {img.shape}, stored as {hdr.get_data_dtype()}")
    print(f"   voxel size (spacing) = {tuple(float(z) for z in hdr.get_zooms())} mm")
    print("   affine (voxel index -> millimetres):")
    for row in img.affine:
        print("      [" + " ".join(f"{v:8.2f}" for v in row) + "]")
    print(f"   axis codes {nib.aff2axcodes(img.affine)}: the array axes point towards these directions")

    # 3. Reorient to RAS ------------------------------------------------------------------------------
    ras = nib.as_closest_canonical(img)
    print("\n3. Reorient to RAS (x to the right, y to the front, z to the head)")
    print(f"   axis codes before {nib.aff2axcodes(img.affine)} -> after {nib.aff2axcodes(ras.affine)}; shape {ras.shape}")
    centre = np.array(ras.shape) // 2
    mm = ras.affine @ np.append(centre, 1.0)
    print(f"   the centre voxel {tuple(int(c) for c in centre)} sits at ({mm[0]:.1f}, {mm[1]:.1f}, {mm[2]:.1f}) mm")

    # 4. Resample to 1 mm voxels ----------------------------------------------------------------------
    target = 1.0
    zooms = np.array(ras.header.get_zooms()[:3])
    factors = zooms / target                                       # how many new voxels per old voxel on each axis
    data = ras.get_fdata(dtype=np.float32)                         # the HU numbers as floats
    resampled = zoom(data, factors, order=1)                       # order=1: linear interpolation
    new_affine = ras.affine.copy()
    new_affine[:3, :3] = ras.affine[:3, :3] / factors              # smaller steps between voxels
    print("\n4. Resample to 1 mm voxels (linear interpolation)")
    print(f"   zoom factors {tuple(float(f) for f in factors)}")
    print(f"   shape {data.shape} -> {resampled.shape}; voxels {data.size:,} -> {resampled.size:,} ({resampled.size / data.size:.1f} times as many)")
    print(f"   float32 size {resampled.nbytes:,} bytes")
    print(f"   new voxel size {tuple(float(np.linalg.norm(new_affine[:3, i])) for i in range(3))} mm")

    # 5. Clip, scale, and build the tensor ------------------------------------------------------------
    lo, hi = -150.0, 250.0                                         # clip to the soft-tissue window
    scaled = (np.clip(resampled, lo, hi) - lo) / (hi - lo)
    tensor = np.transpose(scaled, (2, 1, 0))[None].astype(np.float32)   # (x, y, z) -> [1, D, H, W] with D = z
    print("\n5. The tensor")
    print(f"   clip to [{lo:.0f}, {hi:.0f}] HU and scale to 0..1, then axes (x, y, z) -> [1, D, H, W]")
    print(f"   shape {list(tensor.shape)}, min {tensor.min():.3f}, max {tensor.max():.3f}")

    # 6. A patch and the first 3D layer ---------------------------------------------------------------
    p = 32
    d0, h0, w0 = (s // 2 - p // 2 for s in tensor.shape[1:])
    patch = tensor[:, d0:d0 + p, h0:h0 + p, w0:w0 + p]
    print("\n6. A patch and the first 3D convolution layer")
    print(f"   patch shape {list(patch.shape)} = {patch.size:,} numbers")
    c_in, c_out, k = 1, 8, 3
    weights = c_out * c_in * k ** 3
    print(f"   Conv3d({c_in}, {c_out}, {k}): {c_out} x {c_in} x {k} x {k} x {k} = {weights} weights + {c_out} biases = {weights + c_out} parameters")
    try:
        import torch
        layer = torch.nn.Conv3d(c_in, c_out, kernel_size=k, padding=1)
        count = sum(q.numel() for q in layer.parameters())
        out = layer(torch.from_numpy(patch)[None])                 # add a batch axis: [1, 1, 32, 32, 32]
        print(f"   PyTorch counts {count} parameters; output shape {list(out.shape)} = {out[0].numel():,} numbers")
    except ImportError:
        print(f"   (PyTorch is not installed) output would be [{c_out}, {p}, {p}, {p}] = {c_out * p ** 3:,} numbers")


if __name__ == "__main__":
    main()
