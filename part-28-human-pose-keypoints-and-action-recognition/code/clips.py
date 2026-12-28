"""Fetches the films of this video from Pexels (free to use, Pexels License). They are not stored in this repository."""
import pathlib
import urllib.request

import cv2

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
PEXELS = "https://videos.pexels.com/video-files/{0}/{0}-{1}.mp4"
CLIPS = {"dancer": PEXELS.format(7571381, "hd_1366_720_25fps"),              # one dancer in a white room
         "two": PEXELS.format(10264810, "hd_1366_720_25fps"),                # two dancers
         "four": PEXELS.format(5935462, "hd_1280_720_25fps"),                # four friends on a roof
         "worker": PEXELS.format(5100042, "hd_1280_720_30fps"),              # a worker carries a box down the stairs
         "van": PEXELS.format(9507645, "hd_1280_720_25fps"),                 # a man loads boxes into a van
         "hand": PEXELS.format(9019617, "hd_720_1280_24fps"),                # a hand that makes signs
         "wave": PEXELS.format(10373845, "hd_1280_720_30fps"),               # a woman waves and uses sign language
         "gait": PEXELS.format(4110675, "hd_1280_720_50fps"),                # a man walks with a prosthetic leg
         "skate": PEXELS.format(2791953, "hd_1280_720_25fps")}               # a skateboarder falls on a roof


def fetch(url, file):
    if not file.exists():
        file.parent.mkdir(parents=True, exist_ok=True)
        ask = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (computer vision course)"})
        file.write_bytes(urllib.request.urlopen(ask).read())
    return file


def frames(name, start=0., end=None, per_second=None):
    """A list of pictures (blue, green, red) from second `start` to second `end`."""
    film = cv2.VideoCapture(str(fetch(CLIPS[name], DATA / "clips" / f"v_{CLIPS[name].split('/')[-2]}.mp4")))
    rate, out, i = film.get(cv2.CAP_PROP_FPS), [], 0
    step = rate / (per_second or rate)
    while end is None or len(out) < round((end - start) * (per_second or rate)):
        ok, picture = film.read()
        if not ok:
            break
        if i == round(start * rate + len(out) * step):
            out.append(picture)
        i += 1
    return out
