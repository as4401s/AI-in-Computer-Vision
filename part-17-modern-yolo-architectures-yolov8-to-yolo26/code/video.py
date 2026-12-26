"""YOLO26 on a video, without any clean-up step: a conveyor belt with fruit and vegetables.

What it needs:   the packages of code/yolo_tools.py. The clip (Intel sample videos, CC BY 4.0) is downloaded once
What to expect:  one line per second, and at the end the names that the network used
Try your own:    python code/video.py my_video.mp4
"""
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve
import cv2
from two_heads import found
from yolo_tools import DATA, load, two_heads

CLIP = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/fruit-and-vegetable-detection.mp4"

if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "belt.mp4"
    if not path.exists():
        urlretrieve(CLIP, path)
    model, film = load(), cv2.VideoCapture(str(path))
    rate, number, names, start = round(film.get(cv2.CAP_PROP_FPS)), 0, Counter(), time.perf_counter()
    while True:
        ok, image = film.read()
        if not ok:
            break
        if number % rate == 0:                                  # one picture per second
            heads = two_heads(model, image)
            raw = found(*heads["one2many"], False)
            boxes, scores, kinds = found(*heads["one2one"], False)
            text = ", ".join(f"{model.names[int(k)]} {s:.2f}" for k, s in zip(kinds, scores)) or "nothing"
            print(f"second {number // rate:2d}: first head {len(raw[0]):3d} boxes | second head: {text}")
            names.update(model.names[int(k)] for k in kinds)
        number += 1
    print("names:", dict(names.most_common()))
