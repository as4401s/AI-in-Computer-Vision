"""second_look.py : layer 3 helps layer 1. The finder gives every thing a name, but sometimes it isn't sure.
Then the language model gets three photos of this thing, and picks the word that fits best.

What it needs:   FOLDER/things.json, and the language model of answer.py
What to expect:  about half a minute for every thing with an unsure name

  python second_look.py ../data/table1
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from answer import ask
from watch import WORDS

SURE = .25                                                                     # votes for the winner, divided by the number of photos


def views(folder, thing, count=3):
    """Three photos that show this thing large, cut out around it."""
    z, m, files, best = np.load(folder / "blobs.npz"), np.load(folder / "map.npz"), sorted(folder.glob("*.jpg")), []
    points = (np.array(thing["cubes"]) - m["shift"]) @ m["turn"] / m["scale"]      # from centimetres back into the numbers of the cameras
    for i, view in enumerate(z["views"]):
        p = points @ view[:3, :3].T + view[:3, 3]
        uv = p[:, :2] / p[:, 2:] * z["K"][0, 0] + z["K"][:2, 2]
        lo, hi = uv.min(0), uv.max(0)
        if (lo > 0).all() and (hi < [z["width"], z["height"]]).all() and p[:, 2].min() > 0:
            best.append((float((hi - lo).prod()), i, lo, hi))
    best.sort(key=lambda b: -b[0])
    out = []
    for _, i, lo, hi in best[::max(1, len(best) // count)][:count]:
        photo = Image.open(files[i]).convert("RGB")
        k = photo.width / float(z["width"])
        (x, y), s = (lo + hi) / 2 * k, max(hi - lo) * .62 * k
        out.append(photo.crop((int(x - s), int(y - s), int(x + s), int(y + s))).resize((336, 336), Image.LANCZOS))
    return out


def join(a, b):
    """Two pieces become one thing."""
    a["cubes"], a["outlines"], a["photos"] = a["cubes"] + b["cubes"], a["outlines"] + b["outlines"], max(a["photos"], b["photos"])
    a["low"], a["high"] = np.minimum(a["low"], b["low"]).tolist(), np.maximum(a["high"], b["high"]).tolist()
    a["middle"] = ((np.array(a["low"]) + a["high"]) / 2).tolist()


def unsure(thing):
    return thing["votes"].get(thing["name"], 0) / max(1, thing["photos"]) < SURE


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    things = []
    for t in json.load(open(folder / "things.json")):
        for o in things:                                                       # two unsure pieces that touch each other are probably one thing
            far = np.linalg.norm(np.maximum(np.maximum(np.array(t["low"]) - o["high"], np.array(o["low"]) - t["high"]), 0))
            if unsure(t) and unsure(o) and far < .03:
                join(o, t)
                break
        else:
            things.append(t)
    words = [w for w in WORDS if w != "robot arm"]
    for t in things:
        if not unsure(t):
            continue
        answers = [ask("Which of these words fits best to the thing in the middle of the photo? " + ", ".join(words) + ". Reply with one of these words only.", v, 12).lower().strip(" .") for v in views(folder, t)]
        new = max(set(answers), key=answers.count)
        print(f"{t['name']} (only {t['votes'].get(t['name'], 0) / max(1, t['photos']):.2f} sure): the model says {answers}")
        if new in words:
            t["name"] = new
    json.dump(things, open(folder / "things.json", "w"))
    print(f"{len(things)} things: " + ", ".join(t["name"] for t in things))
