"""Fetches and reads the photos of this video: a desk from the TUM RGB-D dataset, and a castle filmed by a drone.

What it needs:   numpy, opencv-python. The desk: see data/README.md. The castle is fetched from Pexels (Pexels License)
What to expect:  small functions that the other files use
"""
import pathlib
import urllib.request

import cv2
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
K = np.array([[520.9, 0, 325.1], [0, 521.0, 249.7], [0, 0, 1]])           # the lens of the camera (from the page of the dataset)
BEND = np.array([.2312, -.7849, -.0033, -.0001, .9172])                   # how the lens bends straight lines
CASTLE = "https://videos.pexels.com/video-files/11187237/11187237-hd_1280_720_60fps.mp4"


def turn(x, y, z, w):
    """A 3 x 3 rotation from the four numbers in the file."""
    n = 2 / (x * x + y * y + z * z + w * w)
    return np.array([[1 - n * (y * y + z * z), n * (x * y - z * w), n * (x * z + y * w)],
                     [n * (x * y + z * w), 1 - n * (x * x + z * z), n * (y * z - x * w)],
                     [n * (x * z - y * w), n * (y * z + x * w), 1 - n * (x * x + y * y)]])


def desk(step=1):
    """All photos of the desk: file, true rotation and true place of the camera (from cameras on the ceiling)."""
    truth = np.array([line.split() for line in open(DATA / "desk/groundtruth.txt") if line[0] != "#"], float)
    out = []
    for file in sorted((DATA / "desk/rgb").glob("*.png"))[::step]:
        i = np.abs(truth[:, 0] - float(file.stem)).argmin()
        if abs(truth[i, 0] - float(file.stem)) < .02:
            out.append((file, turn(*truth[i, 4:8]), truth[i, 1:4]))
    return out


def read(file):
    """One photo of the desk, with straight lines."""
    return cv2.undistort(cv2.imread(str(file)), K, BEND)


def between(a, b):
    """The true way from camera a to camera b: a point X in camera a is at R X + t in camera b."""
    (_, Ra, ca), (_, Rb, cb) = a, b
    return Rb.T @ Ra, Rb.T @ (ca - cb)


def castle(per_second=2.):
    """Pictures from the drone film of a castle."""
    file = DATA / "castle.mp4"
    if not file.exists():
        ask = urllib.request.Request(CASTLE, headers={"User-Agent": "Mozilla/5.0 (computer vision course)"})
        file.write_bytes(urllib.request.urlopen(ask).read())
    film = cv2.VideoCapture(str(file))
    fps, n, out = film.get(cv2.CAP_PROP_FPS), int(film.get(cv2.CAP_PROP_FRAME_COUNT)), []
    keep = {round(i * fps / per_second) for i in range(int(n / fps * per_second))}
    for i in range(n):
        if not film.grab():
            break
        if i in keep:
            out.append(film.retrieve()[1])
    return out
