"""
compare_formats.py - save the same picture in six file formats and compare size and quality;
then see what happens when a scan with thousands of grey levels is saved as an 8-bit picture.

What it does
    Part 1. Takes the sample photo (Chelsea the cat, 451 x 300 pixels, from scikit-image) and saves it as
            PNG, TIFF (LZW), JPEG, WebP, AVIF and HEIF in memory. For each format it prints the file size,
            how many times smaller than the raw pixels it is, and how far the decoded picture is from the
            original (largest difference and PSNR; "identical" means lossless).
    Part 2. Takes a simulated CT slice (ct_phantom.py), stores it with 4,096 grey levels (12 bits) in a
            16-bit PNG, and then squeezes it into an 8-bit JPEG, counting the grey levels that survive.

What it needs
    Python 3.9 or newer, NumPy, Pillow and scikit-image (pip install numpy pillow scikit-image).
    AVIF needs a recent Pillow (11.3 or newer); HEIF needs pillow-heif (pip install pillow-heif).
    A format that is missing is skipped with a note.

What to expect
    Plain text. The sizes depend on the versions of Pillow and its codecs, so your numbers can differ a
    little from the README; the order of the sizes stays the same.
"""

import io

import numpy as np
from PIL import Image
from skimage import data

from ct_phantom import make_ct_phantom


def psnr(a, b):
    """Peak signal-to-noise ratio in dB between two 8-bit pictures (higher means closer; infinite means identical)."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def encode(image, fmt, **options):
    """Save a PIL image to memory in the given format and return the bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **options)
    return buffer.getvalue()


def part_one():
    """Same photo, six formats."""
    photo = data.chelsea()                                  # uint8 array [300, 451, 3]
    raw_bytes = photo.nbytes
    image = Image.fromarray(photo)
    print("1. The same photo in six formats")
    print(f"   raw pixels: {photo.shape[1]} x {photo.shape[0]} x 3 = {raw_bytes:,} bytes")
    print(f"   {'format':<14}{'bytes':>9}{'smaller by':>12}   {'largest difference':>19}   PSNR")
    jobs = [("PNG", "PNG", {}, "lossless"),
            ("TIFF (LZW)", "TIFF", {"compression": "tiff_lzw"}, "lossless"),
            ("JPEG q90", "JPEG", {"quality": 90}, "lossy"),
            ("WebP q90", "WEBP", {"quality": 90}, "lossy"),
            ("AVIF q90", "AVIF", {"quality": 90}, "lossy"),
            ("HEIF q90", "HEIF", {"quality": 90}, "lossy")]
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()                 # lets Pillow read and write HEIF
    except ImportError:
        pass                                               # HEIF will be skipped below
    for name, fmt, options, kind in jobs:
        try:
            blob = encode(image, fmt, **options)
            decoded = np.array(Image.open(io.BytesIO(blob)).convert("RGB"))
        except Exception as error:                         # a missing codec is reported, not fatal
            print(f"   {name:<14}skipped ({type(error).__name__}: install the codec to include it)")
            continue
        diff = int(np.abs(decoded.astype(int) - photo.astype(int)).max())
        quality = "identical" if diff == 0 else f"{psnr(photo, decoded):.1f} dB"
        print(f"   {name:<14}{len(blob):>9,}{raw_bytes / len(blob):>11.1f}x   {diff:>19}   {quality}")
    lossless_webp = encode(image, "WEBP", lossless=True)
    print(f"   (WebP lossless: {len(lossless_webp):,} bytes, {raw_bytes / len(lossless_webp):.1f}x smaller)")
    print()


def part_two():
    """A scan with thousands of grey levels, saved as an 8-bit picture."""
    hu = make_ct_phantom(256)                               # simulated CT slice in Hounsfield units
    stored = np.clip(hu + 1024, 0, 4095).round().astype(np.uint16)   # 12-bit stored numbers (0 to 4,095)
    levels = len(np.unique(stored))
    print("2. A scan with thousands of grey levels")
    print(f"   simulated CT slice, stored with up to 4,096 levels: {levels:,} different values are present")

    png16 = encode(Image.fromarray(stored), "PNG")          # 16-bit PNG keeps every number
    back = np.array(Image.open(io.BytesIO(png16)))
    print(f"   16-bit PNG: {len(png16):,} bytes, decoded back identical: {bool(np.array_equal(back, stored))}")

    eight = (stored // 16).astype(np.uint8)                 # 4,096 levels -> 256 levels: divide by 16 and drop the rest
    print(f"   squeezed into 8 bits (divide by 16): {len(np.unique(eight))} different values are left")
    jpg = encode(Image.fromarray(eight), "JPEG", quality=90)
    jpg_back = np.array(Image.open(io.BytesIO(jpg)))
    worst_hu = int(np.abs(jpg_back.astype(int) * 16 - stored.astype(int)).max())
    print(f"   8-bit JPEG q90: {len(jpg):,} bytes; after decoding, a value can be off by up to {worst_hu} HU "
          f"(the 8-bit step alone is 16 HU)")
    soft_tissue = (hu > 0) & (hu < 80)
    print(f"   soft tissue pixels (0 to 80 HU): {int(soft_tissue.sum()):,}; in 8 bits they use only "
          f"{len(np.unique(eight[soft_tissue]))} different values, in 12 bits {len(np.unique(stored[soft_tissue]))}")
    print("   this is a simulation, not a real scan")


if __name__ == "__main__":
    part_one()
    part_two()
