"""Fetches the film clips of this video from Pexels (free to use, Pexels License). They are not stored in this repository."""
import pathlib
import urllib.request

import cv2

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
CLIPS = {"highway": (2293417, "hd_1280_720_24fps"),          # cars on a wide road, seen from above, the camera stands still
         "street": (6719462, "hd_1280_720_30fps"),           # a wet street in London: a woman walks in front of the cars
         "drone": (20421059, "hd_1280_720_60fps"),           # a drone flies above a white car, and the car drives under trees
         "belt": (5903898, "hd_1280_720_30fps")}             # packages on a conveyor belt


def path(name):
    number, kind = CLIPS[name]
    file = DATA / f"clips/v_{number}.mp4"
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        ask = urllib.request.Request(f"https://videos.pexels.com/video-files/{number}/{number}-{kind}.mp4",
                                     headers={"User-Agent": "Mozilla/5.0"})
        file.write_bytes(urllib.request.urlopen(ask).read())
    return file


def frames(name, start=0., end=None, per_second=None):
    """A list of pictures (blue, green, red) from second `start` to second `end`."""
    film = cv2.VideoCapture(str(path(name)))
    rate, n = film.get(cv2.CAP_PROP_FPS), int(film.get(cv2.CAP_PROP_FRAME_COUNT))
    step = rate / (per_second or rate)
    wanted = {round(start * rate + i * step) for i in range(int(((end or n / rate) - start) * rate / step + 1e-6))}
    film.set(cv2.CAP_PROP_POS_FRAMES, min(wanted))
    out, i = [], min(wanted)
    while i <= max(wanted):
        ok, picture = film.read()
        if not ok:
            break
        if i in wanted:
            out.append(picture)
        i += 1
    return out
