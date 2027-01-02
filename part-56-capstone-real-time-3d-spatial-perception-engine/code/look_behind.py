"""look_behind.py : nobody has ever seen the place behind the big box. So the arm stretches, and looks with the camera in its hand.

What it needs:   the map of map3d.py, the photo of the hand camera, and the seven angles of the arm at this moment (data/hand.json)
What to expect:  "I don't know" before the look, and a clear answer after it

  python look_behind.py ../data/table1 ../data/hand.jpg
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from answer import Map, use
from live import add, news
from robot import parts
from watch import WORDS, Watcher

if __name__ == "__main__":
    world, file = Map(sys.argv[1]), Path(sys.argv[2])
    question = "Is there room for the small box behind the big box?"
    print(question)
    print("before:", use(world, "space", question))
    # the arm knows its joints, so it knows where its hand is, and the camera sits on the hand
    setup = json.load(open(file.with_suffix(".json")))
    hand = parts(setup["angles"])["hand"]
    eye, ahead = hand @ [*setup["camera"], 1], hand[:3, 2]
    side = np.cross(ahead, [0, 0, 1.])
    side /= np.linalg.norm(side)
    R = np.stack([side, np.cross(ahead, side), ahead])                         # the photo is turned upright
    photo = Image.open(file).convert("RGB")
    f = photo.height / 2 / np.tan(np.radians(setup["view"] / 2))
    K = np.array([[f, 0, photo.width / 2], [0, f, photo.height / 2], [0, 0, 1.]])
    store = file.with_suffix(".seen.npz")
    if store.exists():
        z = np.load(store)
        found, cuts = z["found"], np.unpackbits(z["cut"], axis=-1)[..., :photo.width] > 0
    else:
        watcher = Watcher()
        found = watcher.find(photo)
        cuts = watcher.cut(photo, [f[2:] for f in found])
    add(world, news(world, found, cuts, K, R, -R @ eye[:3], WORDS))
    print("now:   ", use(world, "space", question))
