"""Save the same photo in eight ways and compare them.

What it does : saves the cat photo as PNG, TIFF, JPEG (three qualities), WebP (two kinds) and AVIF,
               opens every file again, and measures how much of the photo came back
What it needs: NumPy and Pillow 11.3 or newer (pip install numpy pillow)
What to expect: the lossless files come back exactly; the smallest JPEG is about 100 times smaller,
               and it is far away from the original
Run          : python code/save_eight_ways.py
               python code/save_eight_ways.py my_photo.png --out saved      (also keeps the files)

Your sizes can differ by a few bytes, because every version of the encoders is a little different.
"""
import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("photo", nargs="?", default=HERE.parent / "data" / "cat.png")
ap.add_argument("--out", help="folder for the eight files")
args = ap.parse_args()

photo = Image.open(args.photo).convert("RGB")
pixels = np.asarray(photo)
raw = pixels.size                                   # one byte for each colour of each pixel
print(f"raw numbers: {photo.width} x {photo.height} x 3 = {raw:,} bytes\n")

WAYS = [("PNG", "png", {}),
        ("TIFF", "tiff", {}),
        ("JPEG, quality 90", "jpeg", {"quality": 90}),
        ("JPEG, quality 50", "jpeg", {"quality": 50}),
        ("JPEG, quality 5", "jpeg", {"quality": 5}),
        ("WebP, lossless", "webp", {"lossless": True, "quality": 100, "method": 6}),
        ("WebP, quality 80", "webp", {"quality": 80}),
        ("AVIF, quality 60", "avif", {"quality": 60})]

print("format                bytes   smaller   came back")
for name, kind, options in WAYS:
    # 1. Save the photo, but into the memory instead of a file.
    box = io.BytesIO()
    photo.save(box, kind, **options)
    size = len(box.getvalue())

    # 2. Open it again, and compare every number with the original.
    again = np.asarray(Image.open(io.BytesIO(box.getvalue())).convert("RGB"))
    error = np.mean((again.astype(float) - pixels) ** 2)
    if error == 0:
        quality = "exactly"
    else:
        # PSNR in decibels: above 40 looks perfect, below 30 you see the damage
        quality = f"{10 * np.log10(255 ** 2 / error):.1f} dB"
    print(f"{name:18}{size:>9,}{raw / size:>8.1f} x   {quality}")

    if args.out:
        folder = Path(args.out)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name.replace(',', '').replace(' ', '_')}.{kind}").write_bytes(box.getvalue())
