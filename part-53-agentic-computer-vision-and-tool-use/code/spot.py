"""
Point, outline, measure: a round spot on a kidney   (Video 53)

What it does:  the talker points at the spot, SAM 2.1 draws the exact line around it, and then we only have to count pixels.
               For comparison, we also ask the talker directly. In our test, it said 12 millimetres. The ruler says 35.
What it needs: everything that tools.py needs, and SAM 2.1 hiera-tiny (Apache 2.0, 160 MB, downloaded at the first start).
Run:           python spot.py
"""
import json
import os
import re

import numpy as np
import torch
from PIL import Image
from transformers import Sam2Model, Sam2Processor

import tools as T

SAM = os.environ.get("SAM", "facebook/sam2.1-hiera-tiny")
WIDE = 394                  # the whole picture is 394 millimetres wide. That is written in the file of the scanner


def main():
    photo = Image.open("../data/kidney.jpg").convert("RGB")
    pixel = WIDE / photo.width
    print("asked directly:", T.ask("This is a CT picture. How wide is the round grey spot next to the kidney on the left side, in millimetres? "
                                   "Answer with one number.", photo, 20), "mm")
    answer = T.ask("Point to the round grey spot below the left kidney in this CT picture. Report the point coordinates in JSON format like this: "
                   '[{"point_2d": [x, y], "label": "spot"}]', photo)
    x, y = json.loads(re.search(r"\[\s*\d+\s*,\s*\d+\s*]", answer)[0])              # from 0 to 1000
    point = [round(x / 1000 * photo.width), round(y / 1000 * photo.height)]
    print("the model points at pixel", point)
    processor, net = Sam2Processor.from_pretrained(SAM), Sam2Model.from_pretrained(SAM).eval()
    q = processor(images=photo, input_points=[[[point]]], input_labels=[[[1]]], return_tensors="pt")
    with torch.inference_mode():
        out = net(**q)
    masks = processor.post_process_masks(out.pred_masks, q["original_sizes"])[0][0].numpy()
    spot = masks[int(out.iou_scores[0, 0].argmax())] > 0                            # SAM draws three lines, and we take the surest one
    wide = int(spot.sum(1).max())
    print(f"the widest row has {wide} pixels, and one pixel is {pixel:.3f} mm: {wide * pixel:.0f} mm")


if __name__ == "__main__":
    main()
