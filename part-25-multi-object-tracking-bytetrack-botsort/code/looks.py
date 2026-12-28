"""What does a thing look like? A short list of numbers for every box (re-identification, the second addition of BoT-SORT).

What it needs:   torch, transformers, opencv-python; 88 MB of weights (DINOv2 small, Apache 2.0)
What to expect:  a class that turns the cut-out of a box into 384 numbers. Similar things get similar numbers

BoT-SORT uses a network that was trained only to recognise people again. We take a general one, DINOv2 from video 13.
"""
import cv2
import numpy as np
import torch
from transformers import Dinov2Model

NAME, SIDE = "facebook/dinov2-small", 126                       # 9 x 9 squares of 14 pixels
MEAN, STD = np.array([.485, .456, .406]), np.array([.229, .224, .225])


class Looks:
    def __init__(self):
        self.model = Dinov2Model.from_pretrained(NAME).eval()

    def __call__(self, picture, boxes):
        """One row of 384 numbers for every box; every row has the length 1."""
        if len(boxes) == 0:
            return np.zeros((0, 384))
        cuts = []
        for x, y, w, h in boxes:
            cut = picture[max(0, int(y - h / 2)):int(y + h / 2) + 1, max(0, int(x - w / 2)):int(x + w / 2) + 1, ::-1]
            cuts.append((cv2.resize(cut, (SIDE, SIDE)) / 255 - MEAN) / STD)
        x = torch.tensor(np.array(cuts), dtype=torch.float32).permute(0, 3, 1, 2)
        with torch.inference_mode():
            out = self.model(pixel_values=x).last_hidden_state[:, 1:].mean(1).numpy()
        return out / np.linalg.norm(out, axis=1)[:, None]
