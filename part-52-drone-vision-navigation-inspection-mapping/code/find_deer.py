"""
Find the deer in the thermal picture   (Video 52)

What it does:  a very small network looks at 157 thermal pictures that it has never seen. Then we move the threshold:
               "only when you are sure", or "show me more".
What it needs: numpy, opencv-python, torch. Pictures and network are in the folder data/.
Run:           python find_deer.py        (about two minutes)
What you see:  threshold 0.4: 190 found, 34 mistakes. Threshold 0.3: 205 found, 155 mistakes.

The pictures: Thermal Drone Deer, flights of the BAMBI project (CC BY 4.0).
"""
import json

import cv2
import numpy as np
import torch

from small_nets import DATA, DeerNet, hills, load, size

if __name__ == "__main__":
    net = load(DeerNet(), "deer.pt")
    labels = json.load(open(DATA + "/deer/labels.json"))
    print("the network:", f"{size(net):,}", "numbers.", len(labels), "pictures,", sum(len(v) for v in labels.values()), "deer")
    answers = []                                                    # (score, was it a deer?)
    for name, boxes in sorted(labels.items()):
        picture = cv2.imread(DATA + "/deer/" + name, 0)
        h, w = picture.shape
        with torch.no_grad():
            out = net(torch.tensor(picture / 255., dtype=torch.float32)[None, None])[0, 0]
        true, used = [(b[0] * w, b[1] * h) for b in boxes], set()
        for score, i, j in sorted(hills(out, .1), reverse=True):    # the surest answer may choose first
            far = [(np.hypot(4 * i + 2 - x, 4 * j + 2 - y), k) for k, (x, y) in enumerate(true) if k not in used]
            hit = bool(far) and min(far)[0] < 30
            if hit:
                used.add(min(far)[1])
            answers.append((score, hit))
    for threshold in (.5, .4, .3, .2):
        found = sum(hit for score, hit in answers if score > threshold)
        mistakes = sum(not hit for score, hit in answers if score > threshold)
        print(f"threshold {threshold}: {found} found, {mistakes} mistakes")
