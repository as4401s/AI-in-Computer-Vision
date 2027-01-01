"""
How many cars are on this map?   Tiled inference   (Video 52)

What it does:  cuts a very big aerial picture into tiles that overlap, lets a small network look at every tile,
               puts all answers together, and throws away the double ones.
What it needs: numpy, opencv-python, torch. The map and the network are in the folder data/.
Run:           python tiles.py            (a few seconds)
               python tiles.py whole      what happens when the whole map has to become small first?
What you see:  63 tiles 9 cars, and a picture cars.jpg

The map: 77 drone photos ("Aukerman" sample data of OpenDroneMap, CC0), put together by us. 8,832 x 6,780 pixels,
one pixel is 3 centimetres. The network has never seen this park. It learned from five cars of another park.
"""
import sys
import time

import cv2
import numpy as np
import torch

from small_nets import DATA, Net, hills, load, size, to_tensor

NET = load(Net(3, 5), "cars.pt")


def network(tile, threshold=.6):
    """One tile -> a list of (score, x, y, length, width, angle), in pixels of the tile."""
    half = cv2.resize(tile, (tile.shape[1] // 2, tile.shape[0] // 2), interpolation=cv2.INTER_AREA)     # it learned with 6 cm per pixel
    h, w = half.shape[:2]
    full = np.full(((h + 31) // 32 * 32, (w + 31) // 32 * 32, 3), 115, np.uint8)
    full[:h, :w] = half
    with torch.no_grad():
        out = NET(to_tensor(full))[0]
    found = []
    for score, i, j in hills(out[0], threshold):
        length, width = out[1, j, i].exp() * 75, out[2, j, i].exp() * 32
        angle = torch.atan2(out[4, j, i], out[3, j, i]) / 2      # a car that is turned by half a circle looks the same
        found.append((score, 2 * (4 * i + 2), 2 * (4 * j + 2), 2 * float(length), 2 * float(width), float(angle)))
    return found


def starts(whole, tile, overlap=.2):
    """Where does every tile begin? The last one ends exactly at the border."""
    step = int(tile * (1 - overlap))
    s = list(range(0, max(1, whole - tile + 1), step))
    return s if s[-1] + tile >= whole else s + [whole - tile]


def clean_up(cars, closer=60):
    """The same car was found in two tiles: keep the one with the better score."""
    keep = []
    for car in sorted(cars, reverse=True):
        if all(np.hypot(car[1] - k[1], car[2] - k[2]) > closer for k in keep):
            keep.append(car)
    return keep


def corners(car):
    """A box that is turned: its four corners."""
    _, x, y, l, w, a = car
    c, s = np.cos(a), np.sin(a)
    return np.array([[x + u * l / 2 * c - v * w / 2 * s, y + u * l / 2 * s + v * w / 2 * c]
                     for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).astype(int)


if __name__ == "__main__":
    photo = cv2.imread(DATA + "/map.jpg")
    print("the map:", photo.shape[1], "x", photo.shape[0], "pixels. The network:", f"{size(NET):,}", "numbers")
    if "whole" in sys.argv:
        small = cv2.resize(photo, (960, round(960 * photo.shape[0] / photo.shape[1])), interpolation=cv2.INTER_AREA)
        print("the whole map, made small: a car has about", round(150 * 960 / photo.shape[1]), "pixels left.", len(network(small)), "cars")
        sys.exit()
    rows, columns = starts(photo.shape[0], 1280), starts(photo.shape[1], 1280)
    t = time.time()

    cars = []
    for y in rows:
        for x in columns:
            tile = photo[y:y+1280, x:x+1280]
            for score, cx, cy, l, w, angle in network(tile):
                cars.append((score, cx + x, cy + y, l, w, angle))
    cars = clean_up(cars)
    print(len(rows) * len(columns), "tiles", len(cars), "cars")

    print("time:", round(time.time() - t, 1), "seconds")
    for car in cars:
        cv2.polylines(photo, [corners(car)], True, (90, 230, 90), 6)
    cv2.imwrite("cars.jpg", photo[2500:4150, 300:2500])
