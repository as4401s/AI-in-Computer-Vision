"""The short film clips of this part, and a helper that cuts them into frames.

What it needs:   opencv-python; about 25 MB are fetched in the first run
What to expect:  imported by the other scripts

The clips come from Pexels (Pexels License: free to use, also without a credit). They are not stored in this repository.
"""
import pathlib
import urllib.request

import cv2

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
CLIPS = {"forklift": (6079421, "hd_1280_720_24fps"),       # a forklift drives through a warehouse
         "aisle": (4477603, "hd_1280_720_30fps"),          # a truck with boxes drives along the shelves
         "street": (6719462, "hd_1280_720_30fps"),         # cars and buses on a wet street
         "gripper": (855859, "hd_1280_720_30fps")}         # a packing machine pushes boxes onto rollers


def clip(name):
    """The path of a clip; it is fetched only once."""
    number, kind = CLIPS[name]
    path = DATA / "clips" / f"v_{number}.mp4"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://videos.pexels.com/video-files/{number}/{number}-{kind}.mp4"
        urllib.request.urlretrieve(url, path)
    return str(path)


def frames(name, start, end, per_second=10):
    """A list of pictures (blue, green, red) between two moments of a clip, in seconds."""
    film = cv2.VideoCapture(clip(name))
    fps = film.get(cv2.CAP_PROP_FPS)
    wanted = [round((start + i / per_second) * fps) for i in range(round((end - start) * per_second))]
    film.set(cv2.CAP_PROP_POS_FRAMES, wanted[0])
    out = []
    for n in range(wanted[0], wanted[-1] + 1):
        ok, picture = film.read()
        if not ok:
            break
        if n in wanted:
            out.append(picture)
    return out
