"""
Where is the landing pad?   (Video 52)

What it does:  looks at 60 pictures of real landings that the network has never seen. From high up it looks for the
               big square, and close to the ground for the small sign in the middle.
What it needs: numpy, opencv-python, torch. Pictures and network are in the folder data/.
Run:           python landing_pad.py
What you see:  one of both found in 55 of 60 pictures

The pictures: KIOS landing pad data set (CC BY 4.0), made smaller by us.
"""
import json

import cv2
import numpy as np
import torch

from small_nets import DATA, Net, load, to_tensor

NET = load(Net(3, 4), "pad.pt")
NAMES = ("the square", "the sign")


def look(picture):
    """-> for the square and for the sign: (score, x, y, size), from 0 to 1 across the picture."""
    with torch.no_grad():
        out = NET(to_tensor(cv2.resize(picture, (320, 320), interpolation=cv2.INTER_AREA)))[0]
    answer = []
    for k in (0, 1):
        p = out[k].sigmoid()
        best = int(p.argmax())
        y, x = best // 80, best % 80
        answer.append((float(p.max()), (x + .5) / 80, (y + .5) / 80, float(out[2 + k, y, x].exp()) * 32 / 320))
    return answer


if __name__ == "__main__":
    labels = json.load(open(DATA + "/landing/labels.json"))
    there, found, any_found = [0, 0], [0, 0], 0
    for name, things in sorted(labels.items()):
        picture = cv2.imread(DATA + "/landing/" + name)
        h, w = picture.shape[:2]
        answer, good = look(picture), []
        for k in (0, 1):
            true = [t for t in things if int(t[0]) == k]
            if not true:
                continue
            _, x, y, a, b = true[0]
            far = np.hypot((answer[k][1] - x) * w, (answer[k][2] - y) * h) / max(np.sqrt(a * w * b * h), 12 / 320 * w)
            good.append(answer[k][0] > .3 and far < .5)          # sure enough, and less than half a pad away
            there[k] += 1
            found[k] += good[-1]
        any_found += any(good)
    for k in (0, 1):
        print(f"{NAMES[k]}: found {found[k]} of {there[k]}")
    print(f"one of both: {any_found} of {len(labels)} pictures")
