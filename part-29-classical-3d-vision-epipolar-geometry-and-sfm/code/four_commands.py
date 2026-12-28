"""COLMAP in four commands: a folder with photos becomes a cloud of points and the place of every camera.
Try it:          python four_commands.py ../data/my_photos          (20 to 60 photos of one thing, taken while you walk around it)
You need:        pip install pycolmap
What comes out:  how many photos got a place, and how many points there are, for both ways
"""
import sys
import tempfile
from pathlib import Path

import pycolmap


def rebuild(photos, work):
    """Four commands: find points, compare all pairs, and then build the cloud in one of two ways."""
    data = work / "data.db"
    pycolmap.extract_features(data, photos)                               # find the points in all photos
    pycolmap.match_exhaustive(data)                                       # compare all pairs of photos
    one = pycolmap.incremental_mapping(data, photos, work)                # build the cloud photo by photo
    both = pycolmap.global_mapping(data, photos, work)                    # or: build it all together
    return one, both


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as work:
        for name, models in zip(("photo by photo", "all together"), rebuild(folder, Path(work))):
            for m in models.values():
                print(f"{name}: {m.num_reg_images()} photos have a place, {m.num_points3D()} points")
