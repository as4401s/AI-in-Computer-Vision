"""Fetches the films of this video. They are not stored in this repository.

street, drone, road: Pexels (free to use, Pexels License). heart: Wikimedia Commons, Zhang and others, 2010 (CC BY 2.0).
robot:               TAP-Vid RGB-Stacking of Google DeepMind (CC BY 4.0), 187 MB. In these films, the truth is known for 30 points
"""
import pathlib
import pickle
import urllib.request
import zipfile

import cv2
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
PEXELS = "https://videos.pexels.com/video-files/{0}/{0}-{1}.mp4"
CLIPS = {"street": PEXELS.format(6719462, "hd_1280_720_30fps"),               # a woman walks in front of the silver car
         "drone": PEXELS.format(20421059, "hd_1280_720_60fps"),               # a car drives under a tree
         "road": PEXELS.format(3602483, "hd_1280_720_60fps"),                 # a road, seen from a car that drives
         "heart": "https://upload.wikimedia.org/wikipedia/commons/a/a1/"
                  "Real-time_MRI_of_a_human_heart_%28short-axis_view%29.ogv"}
ROBOT = "https://storage.googleapis.com/dm-tapnet/tapvid_rgb_stacking.zip"


def fetch(url, file):
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        ask = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (computer vision course)"})
        file.write_bytes(urllib.request.urlopen(ask).read())
    return file


def frames(name, start=0., end=None, per_second=None, wide=None):
    """A list of pictures (blue, green, red) from second `start` to second `end`; wide = the new width in pixels."""
    url = CLIPS[name]
    file = f"v_{url.split('/')[-2]}.mp4" if "pexels" in url else "heart.ogv"
    film = cv2.VideoCapture(str(fetch(url, DATA / "clips" / file)))
    rate, out, i = film.get(cv2.CAP_PROP_FPS), [], 0
    step = rate / (per_second or rate)
    while end is None or len(out) < round((end - start) * (per_second or rate)):
        ok, picture = film.read()
        if not ok:
            break
        if i == round(start * rate + len(out) * step):
            out.append(cv2.resize(picture, (wide, round(picture.shape[0] * wide / picture.shape[1])),
                                  interpolation=cv2.INTER_AREA) if wide else picture)
        i += 1
    return out


class OnlyNumbers(pickle.Unpickler):
    """A pickle file could contain any program. We allow only numpy arrays."""
    def find_class(self, module, name):
        if module.startswith("numpy") and name in ("_reconstruct", "ndarray", "dtype"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"not allowed: {module}.{name}")


def robot(number):
    """One film of the robot: 250 pictures (red, green, blue), 30 points [x, y] from 0 to 1, and: is the point hidden?"""
    file = DATA / f"clips/robot/{number:02d}.npz"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(fetch(ROBOT, DATA / "clips/rgb_stacking.zip")) as z:
            films = OnlyNumbers(z.open("tapvid_rgb_stacking/tapvid_rgb_stacking.pkl")).load()      # needs 3 GB of memory
        for n in TEST:
            np.savez_compressed(DATA / f"clips/robot/{n:02d}.npz", **films[n])
    f = np.load(file)
    return f["video"], f["points"], f["occluded"]


TEST = (0, 1, 3, 5, 7, 9, 10, 12, 14, 19)                                    # ten of the fifty films
