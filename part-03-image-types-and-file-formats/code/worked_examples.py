"""
worked_examples.py - every number we worked by hand in Video 3, computed by code.

What it does
    Reproduces the small calculations from "AI in Computer Vision 3: Image Types and File
    Formats":
      1. the first digital image and how pixel counts have grown,
      2. bit depth: how many grey levels 8, 10, 12 and 16 bits can hold, and what an 8-bit file loses,
      3. channels and colour spaces: one pixel as grey, HSV and CIELAB,
      4. lossy compression: why a JPEG works on blocks of 8 by 8 numbers,
      5. a 16-bit floating-point number (the idea behind OpenEXR),
      6. Hounsfield units: stored number -> HU with the rescale slope and intercept,
      7. window level and width: from HU to a grey picture,
      8. voxel spacing and resampling to equal voxels,
      9. the affine matrix and the two ways of naming the axes (LPS and RAS),
     10. normalisation: ImageNet mean and standard deviation, and Hounsfield clipping,
     11. tensor shapes for a photo and for a 3D patch,
     12. the first layer of a 3D convolutional network: its parameters and its output size,
     13. a whole-slide pathology image: gigapixels, a pyramid and patches,
     14. point clouds, depth images and event streams in bytes.

What it needs
    Python 3.9 or newer and NumPy (pip install numpy). Nothing else, no pictures, no internet.

What to expect
    Plain text printed to the terminal. The expected output is listed in the part README,
    so you can compare line by line.

How to play with it
    Change one number at a time (a bit depth, a window level, the voxel spacing) and run it
    again to see what happens.
"""

import colorsys

import numpy as np

# ---------------------------------------------------------------------------
# Numbers taken from the real CT_small.dcm test file that ships with pydicom.
# dicom_to_tensor.py reads them from the file itself; here they are written down
# so that this script stays NumPy-only.
# ---------------------------------------------------------------------------
CT_RESCALE_SLOPE = 1.0          # RescaleSlope in the header of CT_small.dcm
CT_RESCALE_INTERCEPT = -1024.0  # RescaleIntercept in the header of CT_small.dcm
CT_STORED_MIN, CT_STORED_MAX = 128, 2191   # smallest and largest stored value in CT_small.dcm

# ImageNet statistics used by most pretrained photo models (as in torchvision's documentation and code).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def section_first_image():
    """The first digital image (1957) against a modern phone sensor."""
    print("1. The first digital image")
    side = 176                                   # the 1957 image was 176 pixels on a side
    pixels = side * side
    phone = 4000 * 3000                          # the 12-megapixel sensor from Video 2
    print(f"   1957: {side} x {side} = {pixels:,} pixels")
    print(f"   a 4,000 x 3,000 sensor: {phone:,} pixels = {phone / pixels:.0f} times as many")
    print()


def section_bit_depth():
    """How many grey levels each bit depth can hold, and what an 8-bit copy loses."""
    print("2. Bit depth")
    for bits in (8, 10, 12, 16):
        print(f"   {bits:>2} bits -> 2^{bits} = {2 ** bits:,} grey levels")
    full_hd_bytes = 1920 * 1080 * 3              # 3 channels, 1 byte (8 bits) each
    ct_slice_bytes = 512 * 512 * 2               # one channel, 2 bytes (16 bits) each
    print(f"   a 1,920 x 1,080 colour picture at 8 bits: {full_hd_bytes:,} bytes before compression")
    print(f"   a 512 x 512 scan slice at 16 bits: {ct_slice_bytes:,} bytes before compression")
    # Squeezing 12-bit numbers (0 to 4,095) into 8 bits (0 to 255) merges neighbours.
    merge = 4096 // 256
    low = 62 * merge                             # first 12-bit value that lands on 8-bit value 62
    print(f"   12 bits into 8 bits: {4096:,} / {256} = {merge} neighbouring values become one")
    print(f"   for example the 12-bit values {low} to {low + merge - 1} all become the 8-bit value {low // merge} (divide by {merge} and drop the remainder)")
    print()


def srgb_to_lab(rgb):
    """Convert one sRGB colour (0 to 255 each) to CIELAB (D65 white). Returns (L, a, b)."""
    c = np.asarray(rgb, dtype=float) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)    # undo the gamma curve
    m = np.array([[0.4124564, 0.3575761, 0.1804375],                          # linear RGB -> XYZ
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = m @ lin / np.array([0.95047, 1.0, 1.08883])                        # divide by the white point
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def section_colour():
    """One pixel described three ways: grey, HSV and CIELAB."""
    print("3. Channels and colour spaces")
    r, g, b = 200, 100, 50
    grey = 0.299 * r + 0.587 * g + 0.114 * b     # the grey weights used by OpenCV and many libraries
    print(f"   pixel (R, G, B) = ({r}, {g}, {b})")
    print(f"   grey = 0.299 x {r} + 0.587 x {g} + 0.114 x {b} = {0.299 * r:.1f} + {0.587 * g:.1f} + {0.114 * b:.1f} = {grey:.1f} -> {round(grey)}")
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    print(f"   HSV: hue {h * 360:.0f} degrees, saturation {s:.2f}, value {v:.3f}")
    L, a, bb = srgb_to_lab((r, g, b))
    print(f"   CIELAB: L {L:.1f}, a {a:.1f}, b {bb:.1f}")
    print("   a colour picture with transparency (RGBA) holds 4 numbers per pixel; a grey picture holds 1")
    print()


def dct_matrix(n=8):
    """Return the n x n DCT matrix used by JPEG (orthonormal DCT-II)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.sqrt(2.0 / n) * np.cos((2 * i + 1) * k * np.pi / (2 * n))
    m[0, :] = np.sqrt(1.0 / n)
    return m


def section_lossy():
    """Why JPEG works on 8 x 8 blocks, and why a flat block needs only one number."""
    print("4. Lossy compression: JPEG works on blocks of 8 x 8")
    blocks = (1920 // 8) * (1080 // 8)
    print(f"   a 1,920 x 1,080 picture holds {1920 // 8} x {1080 // 8} = {blocks:,} blocks of 64 numbers")
    flat = np.full((8, 8), 200.0) - 128.0        # JPEG first subtracts 128 from every sample
    d = dct_matrix()
    coeffs = d @ flat @ d.T                      # two-dimensional DCT of the block
    nonzero = int(np.sum(np.abs(coeffs) > 1e-9))
    print(f"   a flat block of 200s becomes 72s after the shift; its DCT has {nonzero} non-zero number out of 64")
    print(f"   that one number (the average, called DC) is {coeffs[0, 0]:.0f}; with a step of 16 it is stored as {round(coeffs[0, 0] / 16)}")
    print()


def section_half_float():
    """A 16-bit floating-point number, the idea behind OpenEXR's half format."""
    print("5. A 16-bit floating-point number")
    info = np.finfo(np.float16)
    print(f"   largest value: {float(info.max):,.0f}; smallest step near 1.0: {float(info.eps):.6f}")
    print(f"   16 bits can name {2 ** 16:,} different values")
    print(f"   0.18 stored in 16 bits becomes {float(np.float16(0.18)):.6f} (a tiny rounding)")
    print()


def section_hounsfield():
    """Stored number -> Hounsfield unit with the DICOM rescale slope and intercept."""
    print("6. Hounsfield units")
    print(f"   HU = slope x stored + intercept, with slope {CT_RESCALE_SLOPE:.0f} and intercept {CT_RESCALE_INTERCEPT:.0f} (from CT_small.dcm)")
    for stored, what in ((1024, "water"), (24, "air"), (CT_STORED_MIN, "smallest stored value in the file"), (CT_STORED_MAX, "largest stored value in the file")):
        hu = CT_RESCALE_SLOPE * stored + CT_RESCALE_INTERCEPT
        print(f"   stored {stored:>5} -> {hu:>7.0f} HU  ({what})")
    forgot = 1024
    print(f"   forget the intercept and water (stored {forgot}) would read {forgot} HU, which is the range of bone")
    print()


def apply_window(hu, level, width):
    """Linear window: HU below level - width/2 become 0, HU above level + width/2 become 255."""
    lo = level - width / 2.0
    return np.clip((np.asarray(hu, dtype=float) - lo) / width, 0.0, 1.0) * 255.0


def section_window():
    """Window level and width: from HU to a grey picture."""
    print("7. Window level and width")
    level, width = 50, 400
    print(f"   soft tissue window: level {level}, width {width} -> from {level - width // 2} to {level + width // 2} HU")
    for hu in (-200, 40, 100, 300):
        print(f"   {hu:>5} HU -> grey {apply_window(hu, level, width):5.1f}")
    print(f"   a window of width {width} spreads {width} HU over 256 greys: {width / 256:.2f} HU per grey step")
    wide = 4000
    print(f"   the full range of 4,000 HU over 256 greys: {wide / 256:.2f} HU per grey step")
    print(f"   lung window (level -500, width 1,500 as our demo setting): -800 HU -> grey {apply_window(-800, -500, 1500):.1f}, 40 HU -> grey {apply_window(40, -500, 1500):.1f}")
    print()


def section_voxels():
    """Voxel spacing and resampling to equal voxels."""
    print("8. Voxel spacing and resampling")
    shape = np.array([60, 512, 512])             # slices, rows, columns
    spacing = np.array([5.0, 0.7, 0.7])          # millimetres between slices, rows, columns
    size_mm = shape * spacing
    print(f"   volume {tuple(int(s) for s in shape)} voxels with spacing {tuple(float(s) for s in spacing)} mm")
    print(f"   physical size = {size_mm[0]:.0f} x {size_mm[1]:.1f} x {size_mm[2]:.1f} mm")
    new_shape = np.round(size_mm / 1.0).astype(int)
    print(f"   resampled to 1 mm voxels: {tuple(int(s) for s in new_shape)}")
    before, after = int(np.prod(shape)), int(np.prod(new_shape))
    print(f"   voxels: {before:,} -> {after:,} ({after / before:.2f} times as many); at float32 that is {after * 4:,} bytes")
    print()


def section_affine():
    """The affine matrix, and LPS against RAS."""
    print("9. The affine matrix")
    affine = np.array([[0.7, 0.0, 0.0, -120.0],
                       [0.0, 0.7, 0.0, -110.0],
                       [0.0, 0.0, 5.0, -75.0],
                       [0.0, 0.0, 0.0, 1.0]])
    voxel = np.array([100, 200, 10, 1.0])        # column, row, slice, and a 1 for the shift
    mm = affine @ voxel
    print(f"   voxel (100, 200, 10) -> x = 0.7 x 100 - 120 = {mm[0]:.0f}, y = 0.7 x 200 - 110 = {mm[1]:.0f}, z = 5 x 10 - 75 = {mm[2]:.0f} mm")
    ras = mm[:3]
    lps = np.array([-ras[0], -ras[1], ras[2]])   # LPS flips the first two axes of RAS
    print(f"   in RAS (x to the right) the point is {tuple(float(v) for v in ras)}: {abs(ras[0]):.0f} mm to the left")
    print(f"   in LPS (x to the left)  the same point is {tuple(float(v) for v in lps)}")
    print()


def section_normalise():
    """ImageNet normalisation for a photo and clipping for a scan."""
    print("10. Normalisation")
    pixel = np.array([200, 100, 50]) / 255.0
    out = (pixel - IMAGENET_MEAN) / IMAGENET_STD
    print(f"   red channel: (200 / 255 - 0.485) / 0.229 = ({pixel[0]:.4f} - 0.485) / 0.229 = {out[0]:.3f}")
    print(f"   all three channels of (200, 100, 50): {[round(float(v), 3) for v in out]}")
    lo, hi = -150.0, 250.0
    for hu in (-300.0, 40.0, 400.0):
        clipped = min(max(hu, lo), hi)
        print(f"   scan: {hu:>6.0f} HU -> clip to [{lo:.0f}, {hi:.0f}] -> {clipped:>5.0f} -> scale (x - {lo:.0f}) / {hi - lo:.0f} = {(clipped - lo) / (hi - lo):.3f}")
    print()


def section_tensors():
    """Tensor shapes for a photo and for a 3D patch."""
    print("11. Tensor shapes")
    h, w = 1080, 1920
    print(f"   photo file -> array [H, W, 3] = [{h}, {w}, 3] of 8-bit numbers = {h * w * 3:,} numbers, {h * w * 3:,} bytes")
    print(f"   -> tensor [C, H, W] = [3, {h}, {w}] of float32 = {h * w * 3:,} numbers, {h * w * 3 * 4:,} bytes (4 times as many bytes)")
    d = 64
    print(f"   3D patch -> tensor [1, D, H, W] = [1, {d}, {d}, {d}] = {d ** 3:,} numbers; a batch of 2 is [2, 1, {d}, {d}, {d}]")
    print()


def section_conv3d():
    """The first layer of a 3D convolutional network."""
    print("12. The first layer of a 3D convolutional network")
    c_in, c_out, k = 1, 8, 3
    weights = c_out * c_in * k * k * k
    biases = c_out
    print(f"   Conv3d(in {c_in}, out {c_out}, kernel {k}): weights = {c_out} x {c_in} x {k} x {k} x {k} = {weights}; biases = {biases}; total {weights + biases}")
    d = 64
    out_numbers = c_out * d * d * d
    print(f"   input patch [1, {d}, {d}, {d}] with padding 1 -> output [{c_out}, {d}, {d}, {d}] = {out_numbers:,} numbers = {out_numbers * 4:,} bytes in float32")
    print(f"   multiply-adds: {out_numbers:,} outputs x {c_in * k ** 3} each = {out_numbers * c_in * k ** 3:,}")
    # For comparison: a 2D layer on a 3-channel photo, Conv2d(in 3, out 16, kernel 3).
    print(f"   for comparison, a 2D layer Conv2d(in 3, out 16, kernel 3) has 16 x 3 x 3 x 3 + 16 = {16 * 3 * 3 * 3 + 16} parameters")
    print()


def section_slide():
    """A whole-slide pathology image."""
    print("13. A whole-slide pathology image")
    w, h = 100_000, 80_000
    pixels = w * h
    print(f"   {w:,} x {h:,} = {pixels:,} pixels = {pixels / 1e9:.0f} gigapixels")
    print(f"   at 3 bytes per pixel: {pixels * 3:,} bytes = {pixels * 3 / 1e9:.0f} GB before compression")
    for level, down in enumerate((1, 4, 16, 64)):
        print(f"   pyramid level {level} (shrunk {down:>2}x): {w // down:,} x {h // down:,}")
    cols, rows = -(-w // 256), -(-h // 256)      # round up: a partly filled patch still counts
    print(f"   patches of 256 x 256 at level 0: {cols} x {rows} = {cols * rows:,}")
    print()


def section_points_depth_events():
    """Point clouds, depth images and event streams in bytes."""
    print("14. Point clouds, depth images and event streams")
    n = 100_000
    print(f"   one LiDAR point = x, y, z, reflectance as float32 = 4 x 4 = 16 bytes; {n:,} points = {n * 16:,} bytes")
    print(f"   a depth image that stores millimetres in 16 bits: value 2,500 -> {2500 / 1000:.1f} m; largest value {2 ** 16 - 1:,} -> {(2 ** 16 - 1) / 1000:.1f} m")
    print("   an event is four numbers: x, y, time and sign (brighter or darker)")
    print()


if __name__ == "__main__":
    section_first_image()
    section_bit_depth()
    section_colour()
    section_lossy()
    section_half_float()
    section_hounsfield()
    section_window()
    section_voxels()
    section_affine()
    section_normalise()
    section_tensors()
    section_conv3d()
    section_slide()
    section_points_depth_events()
