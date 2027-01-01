"""One thousand parcels go through a tunnel with six cameras. Which labels are read, and what happens to the rest?

For every parcel we draw a label, sometimes we damage it (10 percent of them: torn, dirty, wet, wrinkled ...), we put it on
one of the six sides of a box, and we calculate the picture of every camera: the angle, the blur of the belt, the noise, and
sometimes a reflection in the plastic. Then a real barcode reader (ZXing) has to read it. If it can't, a program for printed
letters (Tesseract) reads the address, and asks: do the postal code and the city belong together?

How to run it:   python tunnel.py 1000          (about 10 minutes; python tunnel.py 100 is much quicker)
What you need:   the program Tesseract for the addresses. Without it, the script only counts the barcodes.
What you should see: with more cameras, more labels are read. The full output is in the README of this folder.
"""
import difflib
import re
import shutil
import sys

import cv2
import numpy as np

from labels import CITIES, make_label, read

FOCAL = 6500                                          # focal length of the cameras, in pixels
BELT = 2.5                                            # metres per second
EXPOSURE = 1e-4                                       # seconds: one ten-thousandth
# every camera: where it stands, what it looks at, and which way is up (in metres, the belt moves along x)
CAMERAS = {"top": ((0, 0, 1.5), (0, 0, 0), (0, 1, 0)), "left": ((0, 1.35, .45), (0, 0, .12), (0, 0, 1)),
           "right": ((0, -1.35, .45), (0, 0, .12), (0, 0, 1)), "front": ((1.0, 0, 1.0), (0, 0, .1), (0, 0, 1)),
           "back": ((-1.0, 0, 1.0), (0, 0, .1), (0, 0, 1)), "bottom": ((0, 0, -1.35), (0, 0, 0), (0, 1, 0))}


def damage(label, rng, strength):
    """Something has happened to the label on its way. strength: 0 (a little) to 1 (a lot)."""
    a = label.copy()
    height, width = a.shape
    kind = rng.choice(["scratch", "dirt", "tear", "tape", "smear", "wrinkle"])
    if kind == "scratch":
        for _ in range(int(3 + strength * 14)):
            p = rng.integers(0, [width, height], 2)
            q = p + (rng.normal(0, 1, 2) * width * .5).astype(int)
            cv2.line(a, tuple(map(int, p)), tuple(map(int, q)), int(rng.choice([235, 120])), int(3 + strength * 14), cv2.LINE_AA)
    elif kind == "dirt":
        for _ in range(int(3 + strength * 16)):
            c = rng.integers(0, [width, height], 2)
            size = tuple(int(v) for v in rng.uniform(15, 40 + strength * 110, 2))
            cv2.ellipse(a, tuple(map(int, c)), size, float(rng.uniform(0, 180)), 0, 360, int(rng.integers(40, 120)), -1, cv2.LINE_AA)
    elif kind == "tear":
        edge = width * (1 - .15 - .55 * strength) + np.cumsum(rng.normal(0, 2.5, height))
        gone = np.arange(width)[None] > edge[:, None]
        gone = gone if rng.random() < .5 else gone[:, ::-1]
        a[gone] = 150
    elif kind == "tape":
        w = int(width * (.12 + .3 * strength))
        x = int(rng.integers(0, width - w))
        b = a[:, x:x + w].astype(float)
        a[:, x:x + w] = np.clip(b * (.35 - .25 * strength) + 150 + 20 * rng.random(), 0, 255)
    elif kind == "smear":                              # a wet label: the ink runs
        y0 = int(rng.integers(0, height // 2))
        h = int(height * (.3 + .5 * strength))
        a[y0:y0 + h] = cv2.blur(a[y0:y0 + h], (int(9 + strength * 60), 3))
    else:                                              # wrinkles
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        size = 6 + strength * 26
        dx = size * np.sin(yy / rng.uniform(28, 60) + rng.uniform(0, 6)) * np.sin(xx / rng.uniform(60, 140))
        dy = size * .7 * np.sin(xx / rng.uniform(30, 70))
        a = cv2.remap(a, (xx + dx).astype(np.float32), (yy + dy).astype(np.float32), cv2.INTER_LINEAR, borderValue=200)
        a = np.clip(a * (1 - .35 * strength * (np.sin(xx / 40 + yy / 60) > .4)), 0, 255).astype(np.uint8)
    return a


def make_parcel(rng):
    """A box with a random size and direction. The label sits on a random side that is big enough for it."""
    size = np.array([rng.uniform(.2, .45), rng.uniform(.16, .35), rng.uniform(.08, .3)])
    turn = rng.uniform(0, 2 * np.pi)
    sides = [(axis, sign) for axis in range(3) for sign in (1, -1)]
    big = [(axis, sign) for axis, sign in sides if min(np.delete(size, axis)) >= .11 and max(np.delete(size, axis)) >= .16]
    axis, sign = big[rng.integers(len(big))] if big else (2, 1)
    normal = np.zeros(3)
    normal[axis] = sign
    others = [i for i in range(3) if i != axis]
    short = others[0] if size[others[0]] <= size[others[1]] else others[1]
    right = np.zeros(3)
    right[short] = 1
    up = np.cross(normal, right)
    if rng.random() < .5:
        right, up = -right, -up
    rotation = np.array([[np.cos(turn), -np.sin(turn), 0], [np.sin(turn), np.cos(turn), 0], [0, 0, 1]])
    tilt = rng.uniform(-.12, .12)                      # nobody sticks a label on perfectly straight
    right, up = right * np.cos(tilt) + up * np.sin(tilt), -right * np.sin(tilt) + up * np.cos(tilt)
    centre = rotation @ (normal * size[axis] / 2) + np.array([0, 0, size[2] / 2])
    return dict(centre=centre, normal=rotation @ normal, right=rotation @ right, up=rotation @ up)


def camera_matrix(name):
    """Where a camera is, and its three directions (right, down, forward)."""
    place, target, up = (np.array(v, float) for v in CAMERAS[name])
    forward = target - place
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    return place, np.stack([right, np.cross(forward, right), forward])


def corners_in_picture(parcel, name, height=1200, width=800):
    """The four corners of the label, in the label and in the picture of the camera."""
    place, matrix = camera_matrix(name)
    flat = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    space = np.stack([parcel["centre"] + parcel["right"] * (x / width - .5) * .1 - parcel["up"] * (y / height - .5) * .15 for x, y in flat])
    seen = (space - place) @ matrix.T
    picture = seen[:, :2] / seen[:, 2:] * FOCAL
    low = picture.min(0) - 20
    return flat, (picture - low).astype(np.float32), np.ceil(picture.max(0) - low + 20).astype(int)


def photo(label, parcel, name, rng, plastic):
    """The picture of one camera, or None if it can't see the label."""
    place, matrix = camera_matrix(name)
    ray = parcel["centre"] - place
    facing = -(parcel["normal"] @ (ray / np.linalg.norm(ray)))      # 1: straight from the front, 0: from the side
    if facing < .17:
        return None
    flat, corners, size = corners_in_picture(parcel, name)
    view = cv2.getPerspectiveTransform(flat, corners)
    picture = cv2.warpPerspective(label, view, (int(size[0]), int(size[1])), flags=cv2.INTER_AREA, borderValue=115).astype(np.float32)
    picture = 38 + picture * (172 / 255.) * (.55 + .45 * facing)
    # the belt moves during the picture: smear along the way of the belt in this view
    move = (matrix @ np.array([1, 0, 0]))[:2] * BELT * EXPOSURE / ray.dot(matrix[2]) * FOCAL
    k = int(2 * np.ceil(np.hypot(*move) / 2) + 3)
    smear = np.zeros((k, k), np.float32)
    for s in np.linspace(-.5, .5, 41):
        x, y = k // 2 + move[0] * s, k // 2 + move[1] * s
        i, j = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - i, y - j
        smear[min(j, k - 1), min(i, k - 1)] += (1 - fx) * (1 - fy)
        smear[min(j, k - 1), min(i + 1, k - 1)] += fx * (1 - fy)
        smear[min(j + 1, k - 1), min(i, k - 1)] += (1 - fx) * fy
        smear[min(j + 1, k - 1), min(i + 1, k - 1)] += fx * fy
    picture = cv2.filter2D(picture, -1, smear / smear.sum(), borderType=cv2.BORDER_REPLICATE)
    picture = cv2.GaussianBlur(picture, (0, 0), rng.uniform(.6, 1.1))
    if plastic:                                        # a bright stripe: the flash in the plastic
        yy, xx = np.mgrid[0:picture.shape[0], 0:picture.shape[1]]
        t = rng.uniform(0, np.pi)
        s = (xx - picture.shape[1] * rng.uniform(.2, .8)) * np.cos(t) + (yy - picture.shape[0] * rng.uniform(.2, .8)) * np.sin(t)
        picture += 170 * np.exp(-(s / rng.uniform(12, 45)) ** 2) * rng.uniform(.5, 1.3) + 60 * np.exp(-((s - 60) / 20) ** 2)
    return np.clip(picture + rng.normal(0, 5, picture.shape), 0, 255).astype(np.uint8)


def read_turned(picture):
    """Reads the codes, and if there are none, turns the picture by 30 degrees to both sides and tries again."""
    for angle in (0, 30, -30):
        turned = picture
        if angle:
            h, w = picture.shape
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            n = int(np.hypot(h, w))
            matrix[:, 2] += n / 2 - np.array([w, h]) / 2
            turned = cv2.warpAffine(picture, matrix, (n, n), borderValue=115)
        found = read(turned)
        if found:
            return found
    return {}


def read_address(picture, parcel, name):
    """Cuts out the address, reads it, and believes it only if the postal code and the city belong together."""
    import pytesseract
    flat, corners, _ = corners_in_picture(parcel, name)
    straight = cv2.warpPerspective(picture, cv2.getPerspectiveTransform(corners, flat), (800, 1200), flags=cv2.INTER_CUBIC, borderValue=115)
    address = cv2.normalize(cv2.GaussianBlur(straight[130:380, 30:790], (0, 0), 1), None, 0, 255, cv2.NORM_MINMAX)
    text = pytesseract.image_to_string(address, config="--psm 6")
    answer = None
    for zip_code, city in re.findall(r"(\d{5})\W+([A-Za-z]{4,})", text):
        if zip_code in CITIES and difflib.SequenceMatcher(None, CITIES[zip_code].lower(), city.lower()).ratio() > .75:
            answer = zip_code
    return answer


def main(parcels):
    """Sends the parcels through the tunnel and counts."""
    with_ocr = shutil.which("tesseract") is not None
    groups = {1: ["top"], 3: ["top", "left", "right"], 5: ["top", "left", "right", "front", "back"], 6: list(CAMERAS)}
    good = {n: 0 for n in groups}
    wrong = saved = wrong_city = person = 0
    for i in range(parcels):
        rng = np.random.default_rng(1000 + i)
        label, info = make_label(rng)
        if rng.random() < .1:
            strength = rng.uniform(0, 1)
            label = damage(label, rng, strength)
        parcel = make_parcel(rng)
        plastic = rng.random() < .2
        pictures = {name: photo(label, parcel, name, rng, plastic) for name in CAMERAS}
        found = {name: list(read_turned(p).values()) for name, p in pictures.items() if p is not None}
        for n, names in groups.items():
            good[n] += any(info["id"] in found.get(name, []) for name in names)
        wrong += any(text != info["id"] for texts in found.values() for text in texts)
        if any(info["id"] in texts for texts in found.values()) or not with_ocr:
            continue
        answers = [read_address(p, parcel, name) for name, p in pictures.items() if p is not None]
        answers = [a for a in answers if a]
        if not answers:
            person += 1
        elif answers[-1] == info["zip"]:
            saved += 1
        else:
            wrong_city += 1
    for n in groups:
        print(f"{n} camera{'s' if n > 1 else ' '}: {good[n]} of {parcels} labels are read at the first try ({good[n] / parcels:.1%})")
    print(f"a wrong number was read: {wrong} times")
    if with_ocr:
        print(f"of the other {parcels - good[6]} parcels, the address saves {saved}, {wrong_city} go to a wrong city, and {person} wait for a person")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
