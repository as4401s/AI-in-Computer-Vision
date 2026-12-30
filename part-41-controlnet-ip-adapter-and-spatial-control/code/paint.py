"""paint.py : a line drawing says where, a sentence or an example picture says how.

  python paint.py                                   one drawing, four sentences
  python paint.py mine.png "a yellow butterfly"     your own drawing: black lines on white paper, 128 x 128 or any other square
  python paint.py shapes                            a heart, a star and a fish, for a network that only knows butterflies
  python paint.py example                           only an example picture, no words
  python paint.py both                              the drawing and the example together
  python paint.py fit                               how well do 128 pictures fit to their drawings? (1 = perfect)

What it needs:   torch, numpy, pillow, opencv-python, the trained networks in data/out
What to expect:  a picture in data/out after a few seconds. `fit` needs one to three minutes.
"""
import sys
from math import cos, pi, sin

import cv2
import numpy as np
import torch
from PIL import Image

from controlnet import Controlled, ControlNet, painter
from flow import paint
from ip_adapter import IPAdapter
from pictures import DATA, load, outline, scene, sheet, to_hint
from text import vectors
from train_controlnet import compressor, fits
from train_ip import TEST, examples


def trained(net, name):
    """Loads the numbers that a helper has learned."""
    saved = torch.load(DATA / "out" / name, weights_only=True)
    net.load_state_dict({k: v.float() for k, v in saved.items()})
    return net.eval()


def pictures(net, text, size, seed):
    """Paints one latent for every sentence, and unpacks it to a picture."""
    torch.manual_seed(seed)
    z = paint(net, (len(text), 4, 16, 16), text, steps=25, w=3.)
    with torch.no_grad():
        return torch.cat([compressor().decoder(z[i:i + 32] * size) for i in range(0, len(z), 32)])


def paper(lines):
    """A line drawing as a picture with three colours, for the result."""
    return (1 - 2 * to_hint(lines)).repeat(1, 3, 1, 1)


def shape(points):
    """The line around a shape. The points are between 0 and 1."""
    mask = np.zeros((512, 512), np.uint8)
    cv2.fillPoly(mask, [np.round(np.array(points) * 512).astype(np.int32)], 1)
    return outline(cv2.resize(mask, (128, 128), interpolation=cv2.INTER_AREA) > 0)


def heart_star_fish():
    turn = np.linspace(0, 2 * pi, 200)
    heart = [[.5 + .384 * sin(t) ** 3, .47 - .024 * (13 * cos(t) - 5 * cos(2 * t) - 2 * cos(3 * t) - cos(4 * t))] for t in turn]
    star = [[.5 + r * sin(k * pi / 5), .53 - r * cos(k * pi / 5)] for k, r in enumerate([.42, .18] * 5)]
    body = [[.62 + .27 * cos(t), .5 + .19 * sin(t)] for t in np.linspace(1.12 * pi, 2.88 * pi, 80)]
    return np.stack([shape(p) for p in (heart, star, body + [[.12, .74], [.2, .5], [.12, .26]])])


def random_drawings(count, seed):
    """New drawings: one, two or three butterflies, somewhere."""
    photos, masks, _ = load()
    rng = np.random.default_rng(seed)
    return np.stack([outline(scene(photos, masks, rng.integers(0, len(photos), 1 + k % 3), rng)[1]) for k in range(count)])


def test_photos(which=(1, 11, 13, 7)):
    """Butterflies that the IP-Adapter has never seen: the photos and their 512 numbers from CLIP."""
    photos, _, _ = load()
    i = np.random.default_rng(0).permutation(len(photos))[-TEST:][list(which)]
    return torch.from_numpy(photos[i]).float().permute(0, 3, 1, 2) / 127.5 - 1, examples()[i]


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "words"
    net, size = painter()
    control, adapter = trained(ControlNet(net), "controlnet.pt"), trained(IPAdapter(net), "ip_adapter.pt")

    if what == "fit":
        photos, masks, sentences = load()
        rng, lines, text = np.random.default_rng(21), [], []
        for k in range(128):                                                         # 128 new drawings, with a sentence for each
            text.append(sentences[int(rng.integers(len(photos)))])
            lines.append(outline(scene(photos, masks, rng.integers(0, len(photos), [1, 1, 2, 3][k % 4]), rng)[1]))
        lines = np.stack(lines)
        for name, helper in (("without the helper", None), ("with the helper", control)):
            x = pictures(Controlled(net, helper, to_hint(lines)), vectors(text), size, seed=0)
            print(f"{name:20s} the overlap with the drawing: {fits(x, lines):.2f}")
        sys.exit()

    seed = 4
    if what in ("example", "both"):
        photos, numbers = test_photos()
        text = net.no_text(torch.zeros(4, 512))
        lines = random_drawings(4, 8)
        net = Controlled(net, control if what == "both" else None, to_hint(lines), adapter=adapter, example=numbers)
        rows = [photos] + ([paper(lines)] if what == "both" else [])
    elif what == "shapes":
        lines, text = heart_star_fish(), vectors(["a yellow butterfly", "a brown and black butterfly", "an orange and brown butterfly"])
        net, rows, seed = Controlled(net, control, to_hint(lines)), [paper(lines)], 2
    else:
        if what == "words":
            line, sentences = random_drawings(2, 81)[1], ["a yellow butterfly", "a white and black butterfly", "a brown butterfly", "a red and black butterfly"]
        else:
            mine = np.asarray(Image.open(what).convert("L").resize((128, 128), Image.LANCZOS))
            line, sentences = ((mine < 128) * 255).astype(np.uint8), [sys.argv[2] if len(sys.argv) > 2 else "a yellow butterfly"] * 4
        lines, text = np.stack([line] * 4), vectors(sentences)
        net, rows = Controlled(net, control, to_hint(lines)), [paper(lines)]

    rows.append(pictures(net, text, size, seed))
    name = "mine" if what.endswith((".png", ".jpg")) else what
    sheet(torch.cat(rows), len(text), f"paint_{name}.jpg")
    print(f"data/out/paint_{name}.jpg : {len(text)} pictures")
