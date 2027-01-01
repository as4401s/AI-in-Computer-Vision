"""
How green is this field really?   (Video 52)

What it does:  reads two raw pictures of one camera with many eyes: the red light and the near infrared light.
               It turns the raw numbers into "how much light does the field throw back?",
               lays one picture exactly on top of the other, and calculates the NDVI of every pixel.
What it needs: numpy, opencv-python, pillow. The two pictures are in the folder data/.
Run:           python ndvi.py
What you see:  ground 0.24, plants 0.87, and a coloured picture ndvi.png

The pictures: a field near Jülich in Germany, March 2024, from a height of 20 metres ("Bürgewald" sample data of
OpenDroneMap, CC0). The camera writes its own measurements into every file, and we read them from there.
"""
import os
import re

import cv2
import numpy as np
from PIL import Image

cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)      # the camera writes a few tags that OpenCV does not know
HERE = os.path.dirname(os.path.abspath(__file__))


def read(name):
    """The raw picture, and the small text inside the file in which the camera tells us how it took the picture."""
    path = os.path.join(HERE, "..", "data", name)
    raw = open(path, "rb").read()
    text = raw[raw.find(b"<x:xmpmeta"):raw.find(b"</x:xmpmeta>")].decode(errors="ignore")

    def numbers(tag):
        inside = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S).group(1)
        return [float(v) for v in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", re.sub(r"<[^>]+>", " ", inside))]

    with Image.open(path) as im:
        photo = im.getexif().get_ifd(0x8769)
    info = dict(numbers=numbers, seconds=float(photo[33434]), gain=photo[34867] / 100, scale=float(photo[41486]))
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float64), info


def to_light(picture):
    """Raw numbers -> which share of the light does the field throw back? 0 = nothing, 1 = everything."""
    image, info = picture
    numbers = info["numbers"]
    h, w = image.shape
    # 1. the corners of a lens are darker than the middle: the camera knows how much
    x, y = np.arange(w)[None] / w, np.arange(h)[:, None] / h
    powers = numbers("Camera:VignettingPolynomial2DName")
    corner = sum(c * x ** int(a) * y ** int(b)
                 for c, a, b in zip(numbers("Camera:VignettingPolynomial2D"), powers[::2], powers[1::2]))
    # 2. take away the dark current, and take out the exposure time and the gain
    a1, a2, a3 = numbers("MicaSense:RadiometricCalibration")
    row = np.arange(h)[:, None]
    p = (image - numbers("MicaSense:DarkRowValue")[0]) / 65536
    light = corner * a1 / info["gain"] * p / (info["seconds"] + a2 * row - a3 * info["seconds"] * row)
    # 3. straighten the lens
    f = numbers("Camera:PerspectiveFocalLength")[0] * info["scale"]
    cx, cy = [v * info["scale"] for v in numbers("Camera:PrincipalPoint")]
    d = numbers("Camera:PerspectiveDistortion")
    light = cv2.undistort(light, np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]]), np.array([d[0], d[1], d[3], d[4], d[2]]))
    # 4. compare it with the light that came from the sky (the small sensor on top of the drone)
    return (light * np.pi / (numbers("DLS:HorizontalIrradiance")[0] * 0.01)).astype(np.float32)


def edges(image):
    """Only the edges: a leaf is dark in red and bright in near infrared, but its edge is an edge in both."""
    small = cv2.GaussianBlur(np.clip(image / np.percentile(image, 99), 0, 1).astype(np.float32), (0, 0), 1.2)
    e = np.hypot(cv2.Sobel(small, cv2.CV_32F, 1, 0), cv2.Sobel(small, cv2.CV_32F, 0, 1))
    return (e - cv2.GaussianBlur(e, (0, 0), 25)).astype(np.float64)


def lay_on_top(moving, fixed, size=600):
    """Each eye sits at another place. We ask twelve pieces of the picture how far they are shifted, and move the picture."""
    a, b = edges(fixed), edges(moving)
    h, w = fixed.shape
    window = cv2.createHanningWindow((size, size), cv2.CV_64F)
    here, there = [], []
    for y in np.linspace(0, h - size, 3).astype(int):
        for x in np.linspace(0, w - size, 4).astype(int):
            (dx, dy), _ = cv2.phaseCorrelate(a[y:y + size, x:x + size], b[y:y + size, x:x + size], window)
            here.append((x + size / 2, y + size / 2))
            there.append((x + size / 2 + dx, y + size / 2 + dy))
    move, _ = cv2.estimateAffine2D(np.float32(here), np.float32(there), ransacReprojThreshold=2.0)
    shift = move @ [w / 2, h / 2, 1] - [w / 2, h / 2]
    print("shift between the two eyes:", shift.round(1), "pixels")
    return cv2.warpAffine(moving, move, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def colours(ndvi):
    """brown = bare, yellow = a bit, green = a lot"""
    steps = [(0, (60, 42, 92)), (.15, (70, 92, 160)), (.35, (96, 170, 225)), (.55, (90, 215, 215)), (.75, (70, 180, 90)), (1, (40, 105, 16))]
    at, col = np.array([s[0] for s in steps]), np.array([s[1] for s in steps], float)
    return np.dstack([np.interp(np.clip(ndvi, 0, 1), at, col[:, k]) for k in range(3)]).astype(np.uint8)


if __name__ == "__main__":
    red  = to_light(read("red.tif"))
    nir  = to_light(read("near_infrared.tif"))
    nir  = lay_on_top(nir, red)
    ndvi = (nir - red) / (nir + red)

    ground = np.s_[:, 360:500]       # the tractor track beside the plants
    plants = np.s_[:, 560:1200]      # the green part
    print("ground", round(float(np.median(ndvi[ground])), 2))
    print("plants", round(float(np.median(ndvi[plants])), 2))
    cv2.imwrite("ndvi.png", colours(ndvi))
