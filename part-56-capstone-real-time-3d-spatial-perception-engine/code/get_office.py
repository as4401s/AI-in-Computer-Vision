"""get_office.py : takes 48 photos out of a real film of an office, and the depth pictures that belong to them.

What it needs:   pillow, and the film "freiburg3_long_office_household" of the TUM RGB-D data set (Technical University of Munich, CC BY 4.0), unpacked
What to expect:  48 photos and 48 depth pictures in ../data/office

  python get_office.py path/to/rgbd_dataset_freiburg3_long_office_household
"""
import json
import shutil
import sys
from pathlib import Path

from PIL import Image

film, out = Path(sys.argv[1]), Path(__file__).resolve().parent.parent / "data" / "office"


def times(name):
    """The list of pictures, with the second when each one was taken."""
    return [(float(a), b) for a, b in (line.split()[:2] for line in open(film / name) if not line.startswith("#"))]


photos, depths = times("rgb.txt"), times("depth.txt")
for k, shot in enumerate(json.load(open(out / "truth.json"))):
    photo = min(photos, key=lambda p: abs(p[0] - shot["t"]))
    depth = min(depths, key=lambda p: abs(p[0] - shot["t"]))
    Image.open(film / photo[1]).convert("RGB").save(out / f"{k:03d}.jpg", quality=95)
    shutil.copy(film / depth[1], out / f"{k:03d}.depth.png")
print("48 photos are in", out)
