"""Our new colleague: one frozen eye (DINOv2), and two small heads.

Head 1 looks at the whole X-ray and answers three questions: water around the lung? air around the lung? heart too big?
Head 2 looks at every small piece and says: lung, heart, or something else. With this map, we measure the heart.
It is made for learning, with a small eye and a few thousand pictures.

How to run it:   pip install torch transformers pillow numpy
                 python colleague.py ../data/xrays/heart_1.jpg
What you should see: three numbers, the heart ratio, and a picture "map.png" with the lungs in blue and the heart in red.
The first start downloads DINOv2-small (Meta, Apache License 2.0, 85 MB).
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS = ["water around the lung", "air around the lung", "heart too big"]
SIZE, GRID = 448, 32                                # the eye cuts 448 x 448 pixels into 32 x 32 pieces of 14 pixels


class Heads(nn.Module):
    """Two small heads. Both of them use the same numbers from the eye."""

    def __init__(self):
        super().__init__()
        self.whole = nn.Sequential(nn.Dropout(0.5), nn.Linear(768, 3))      # looks at the picture as a whole
        self.norm = nn.LayerNorm(384)
        self.where = nn.Linear(384, 3)                                      # where should each question look?
        self.what = nn.Sequential(nn.Dropout(0.5), nn.Linear(384, 3))       # what does it see there?
        self.draw = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 3 * 16))

    def questions(self, whole, pieces):
        """whole: 768 numbers for a picture. pieces: 16 x 16 pieces with 384 numbers. Answers: three scores."""
        pieces = self.norm(pieces)
        look = self.where(pieces).softmax(1)
        return self.whole(whole) + (look * self.what(pieces)).sum(1)

    def map(self, pieces):
        """pieces: 32 x 32 pieces with 384 numbers. The map has 128 x 128 points and 3 classes."""
        x = self.draw(pieces).view(len(pieces), GRID, GRID, 48).permute(0, 3, 1, 2)
        return F.pixel_shuffle(x, 4)


def coarse(pieces):
    """Four pieces become one: 32 x 32 -> 16 x 16. That is enough for the three questions."""
    n = len(pieces)
    x = pieces.view(n, GRID, GRID, 384).permute(0, 3, 1, 2)
    return F.avg_pool2d(x, 2).permute(0, 2, 3, 1).reshape(n, 256, 384)


class Colleague:
    """The eye and the two heads together."""

    def __init__(self, weights=os.path.join(HERE, "..", "data", "heads.pt"), eye="facebook/dinov2-small"):
        from transformers import AutoModel
        self.eye = AutoModel.from_pretrained(eye).eval()
        saved = torch.load(weights, map_location="cpu")
        self.heads = Heads().eval()
        self.heads.load_state_dict(saved["heads"])
        self.mean, self.spread = saved["mean"], saved["spread"]

    @torch.inference_mode()
    def look(self, picture):
        """One X-ray (a grey picture) -> the 768 numbers for the whole, and 32 x 32 pieces x 384 numbers."""
        grey = Image.fromarray(np.asarray(picture)).convert("L").resize((SIZE, SIZE), Image.LANCZOS)
        x = torch.from_numpy(np.asarray(grey, np.float32) / 255)[None].repeat(3, 1, 1)
        x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        out = self.eye(pixel_values=x[None]).last_hidden_state
        return torch.cat([out[:, 0], out[:, 1:].mean(1)], 1), out[:, 1:]

    @torch.inference_mode()
    def __call__(self, picture):
        """Three answers between 0 and 1, and the map (0 = something else, 1 = lung, 2 = heart)."""
        whole, pieces = self.look(picture)
        answers = self.heads.questions((whole - self.mean) / self.spread, coarse(pieces)).sigmoid()[0].numpy()
        drawn = F.interpolate(self.heads.map(pieces), size=512, mode="bilinear").argmax(1)[0].numpy()
        return answers, drawn


def biggest(mask, n):
    """Only the n biggest spots of a mask. A small wrong dot shouldn't change the measurement."""
    todo, label, sizes = mask.copy(), np.zeros(mask.shape, int), []
    for y, x in zip(*np.where(mask)):
        if not todo[y, x]:
            continue
        stack, size = [(y, x)], 0
        todo[y, x] = False
        while stack:
            a, b = stack.pop()
            label[a, b] = len(sizes) + 1
            size += 1
            for c, d in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if 0 <= c < mask.shape[0] and 0 <= d < mask.shape[1] and todo[c, d]:
                    todo[c, d] = False
                    stack.append((c, d))
        sizes.append(size)
    keep = np.argsort(sizes)[::-1][:n] + 1
    return np.isin(label, keep)


def heart_ratio(drawn):
    """Width of the heart divided by the widest place of the chest, both in pixels of the map."""
    heart, lungs = biggest(drawn == 2, 1), biggest(drawn == 1, 2)
    columns = np.where(heart.any(0))[0]
    heart_width = columns[-1] - columns[0] + 1
    chest_width = 0
    for row in lungs:                                # the chest: from the left edge of one lung to the right edge of the other
        inside = np.where(row)[0]
        if len(inside):
            chest_width = max(chest_width, inside[-1] - inside[0] + 1)
    return heart_width / chest_width, int(heart_width), int(chest_width)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "xrays", "heart_1.jpg")
    xray = Image.open(path).convert("L")
    answers, drawn = Colleague()(xray)
    for question, answer in zip(QUESTIONS, answers):
        print(f"{question:24s} {answer:.0%}")
    ratio, heart, chest = heart_ratio(drawn)
    print(f"heart ratio: {heart} / {chest} pixels = {ratio:.2f}")
    base = np.stack([np.asarray(xray.resize((512, 512)), np.float32)] * 3, -1)
    for value, colour in ((1, (54, 214, 255)), (2, (255, 120, 104))):
        base[drawn == value] = 0.55 * base[drawn == value] + 0.45 * np.array(colour)
    Image.fromarray(base.astype(np.uint8)).save("map.png")
    print("map.png shows the lungs and the heart")
