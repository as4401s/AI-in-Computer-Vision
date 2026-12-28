"""VideoMAE on your own film. SHOWN, NOT RUN: we did not run this file for the video.

Why not:         the weights have the licence CC BY-NC 4.0 (December 2026): no commercial use.
                 For our own tests we use SlowFast (Apache 2.0) and Video Swin (BSD 3-Clause), see actions.py
What it needs:   torch, transformers, opencv-python
What to expect:  the five best guesses out of the 400 actions of Kinetics

The calls follow the model card of MCG-NJU/videomae-base-finetuned-kinetics (read on 28 December 2026).
"""
import sys

import cv2
import numpy as np
import torch


def sixteen(path):
    """16 pictures, spread over the whole film."""
    film, out = cv2.VideoCapture(path), []
    for i in np.linspace(0, film.get(cv2.CAP_PROP_FRAME_COUNT) - 1, 16).astype(int):
        film.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        out.append(film.read()[1][..., ::-1])
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("python videomae_tool.py my_film.mp4      (please read the licence first)")
    from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
    name = "MCG-NJU/videomae-base-finetuned-kinetics"
    prepare, net = VideoMAEImageProcessor.from_pretrained(name), VideoMAEForVideoClassification.from_pretrained(name).eval()
    with torch.inference_mode():
        sure = net(**prepare(sixteen(sys.argv[1]), return_tensors="pt")).logits.softmax(1)[0]
    for i in sure.argsort(descending=True)[:5]:
        print(f"{net.config.id2label[int(i)]:30s} {100 * sure[i]:.0f} %")
