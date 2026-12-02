"""
ct_phantom.py - a small simulated CT slice (a "phantom") built from ellipses.

What it does
    Draws a made-up cross-section of a body so that the other scripts in this folder have a
    scan to work with that needs no download and has no patient behind it. It is a SIMULATION,
    not a real scan.

    The picture holds Hounsfield units (HU), the scale CT scanners use:
        air  = -1000 HU      lungs = about -800 HU     fat = about -100 HU
        water = 0 HU         soft tissue = about 40 HU   bone = several hundred HU

What it needs
    Python 3.9 or newer and NumPy.

What to expect
    Run `python ct_phantom.py` to print the size of the slice and the range of its values.
    The other scripts import make_ct_phantom() and make_ct_volume() from this file.
"""

import numpy as np

AIR_HU = -1000.0      # air by definition of the Hounsfield scale
WATER_HU = 0.0        # water by definition of the Hounsfield scale


def _ellipse(size, cx, cy, rx, ry):
    """Return a True/False mask of an ellipse on a size x size grid (centre cx, cy and radii rx, ry in 0..1 units)."""
    y, x = np.mgrid[0:size, 0:size] / (size - 1)          # pixel coordinates scaled to 0..1
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0


def make_ct_phantom(size=256, slice_shift=0.0, noise_hu=8.0, seed=0):
    """Return a size x size float array of HU values for one simulated slice.

    slice_shift moves the organs a little so that a stack of slices looks like a 3D body.
    noise_hu is the spread of the random noise, in HU (real scanners have noise too).
    """
    hu = np.full((size, size), AIR_HU)                                          # start with air everywhere
    body = _ellipse(size, 0.5, 0.52, 0.42, 0.34)                                # the body outline
    hu[body] = 40.0                                                             # soft tissue
    fat = body & ~_ellipse(size, 0.5, 0.52, 0.39, 0.31)                         # a thin ring of fat under the skin
    hu[fat] = -100.0
    for cx in (0.36, 0.64):                                                     # two lungs, full of air
        hu[_ellipse(size, cx, 0.47 + 0.01 * slice_shift, 0.12, 0.17)] = -800.0
    hu[_ellipse(size, 0.5, 0.70, 0.045, 0.05)] = 400.0                          # a vertebra (bone) at the back
    hu[_ellipse(size, 0.5, 0.57, 0.05, 0.05)] = 120.0                           # a blood-filled vessel
    hu[_ellipse(size, 0.31 + 0.02 * slice_shift, 0.42, 0.018, 0.018)] = 60.0    # a small bright spot inside the left lung
    rng = np.random.default_rng(seed)                                           # fixed seed: same noise every run
    hu = hu + rng.normal(0.0, noise_hu, hu.shape)                               # scanner noise
    return hu


def make_ct_volume(size=64, slices=24, seed=0):
    """Return a [slices, size, size] float array: a stack of phantom slices (one HU number per voxel)."""
    return np.stack([make_ct_phantom(size, slice_shift=(k - slices / 2) / slices * 2, seed=seed + k)
                     for k in range(slices)])


if __name__ == "__main__":
    slice_hu = make_ct_phantom()
    print(f"simulated CT slice: shape {slice_hu.shape}, HU from {slice_hu.min():.0f} to {slice_hu.max():.0f}")
    print("this is a simulation, not a real scan")
