"""What is on this street, and where is it? An open detector, and then a little bit of school maths.

How to run it:   python detect.py
What you need:   pip install torch transformers pillow  (the network is loaded once, about 80 MB)
What it does:    1. RT-DETRv2 (Apache 2.0) finds the cars in one picture of a real street.
                 2. We take the place where the tyres touch the road, and get metres from it.
The picture comes from PandaSet (Hesai and Scale AI, CC BY 4.0). Plates and faces are blurred.
"""
from PIL import Image
from transformers import pipeline

find = pipeline("object-detection", "PekingU/rtdetr_v2_r18vd")
image = Image.open("../data/street.jpg")
things = find(image, threshold=0.5)
for t in things:
    print(t["label"], round(t["score"], 2), t["box"])
f, cx, cy, height = 1970, 970, 483, 2.12   # our camera
for t in things:
    b = t["box"]
    down = b["ymax"] - cy                  # pixels below the horizon
    ahead = f * height / down              # metres
    right = ((b["xmin"] + b["xmax"]) / 2 - cx) * ahead / f
    print(t["label"], round(ahead, 1), "m ahead,", round(right, 1), "m to the right")
