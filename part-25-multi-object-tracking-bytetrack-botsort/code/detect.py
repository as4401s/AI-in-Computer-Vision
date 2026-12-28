"""The detectors: they look at every picture on its own, and give boxes with scores. They know nothing about numbers or time.

What it needs:   torch, transformers, opencv-python; 80 MB (RT-DETRv2 with ResNet-18) and 690 MB (Grounding DINO tiny) of weights,
                 both Apache 2.0, and the clips
What to expect:  data/results/<clip>.npz with the boxes and scores of every picture, also the unsure ones (from 0.1 on).
                 On two processor cores: a third of a second per picture for RT-DETRv2, three seconds for Grounding DINO

RT-DETRv2 is fast, but it learned from normal photos. From above, it calls a car a cell phone, and a tree broccoli.
So for the drone, the road from above and the packages, we use the detector that can read (video 20).
"""
import sys

import numpy as np
import torch
from transformers import (AutoImageProcessor, AutoProcessor, GroundingDinoForObjectDetection,
                          RTDetrV2ForObjectDetection)

from clips import DATA, frames
from tracker import iou

FAST, READS = "PekingU/rtdetr_v2_r18vd", "IDEA-Research/grounding-dino-tiny"
CARS = [2, 5, 7]                                               # car, bus and truck in the COCO list
JOBS = {"street": (6, 15, 30, None),                           # from second, to second, pictures per second, word
        "drone": (28, 46, 10, "a car."),
        "belt": (0, 8, 10, "a package."),
        "highway": (0, 14, 12, "a car.")}
torch.set_grad_enabled(False)


def clean(corners, scores, size, same):
    """[left, top, right, bottom] -> [x, y, width, height] with the middle; double boxes and huge boxes go out."""
    boxes, keep = np.c_[(corners[:, :2] + corners[:, 2:]) / 2, corners[:, 2:] - corners[:, :2]], []
    for i in np.argsort(-scores):
        small = boxes[i, 2] * boxes[i, 3] < size[0] * size[1] / 5
        if small and (not keep or iou(boxes[i], boxes[keep]).max() < same):
            keep.append(i)
    return boxes[keep], scores[keep]


class Fast:
    """RT-DETRv2: for cars that we see from the side."""
    def __init__(self):
        self.model = RTDetrV2ForObjectDetection.from_pretrained(FAST).eval()
        self.processor = AutoImageProcessor.from_pretrained(FAST)

    def __call__(self, picture, sure=.1):
        x = self.processor(images=picture[:, :, ::-1].copy(), return_tensors="pt")
        out = self.processor.post_process_object_detection(self.model(**x), threshold=sure,
                                                           target_sizes=[picture.shape[:2]])[0]
        fits = np.isin(out["labels"].numpy(), CARS)
        return clean(out["boxes"].numpy()[fits], out["scores"].numpy()[fits], picture.shape, .7)


class Reads:
    """Grounding DINO: finds everything that fits a word."""
    def __init__(self, word):
        self.model = GroundingDinoForObjectDetection.from_pretrained(READS).eval()
        self.processor, self.word = AutoProcessor.from_pretrained(READS), word

    def __call__(self, picture, sure=.1):
        x = self.processor(images=picture[:, :, ::-1].copy(), text=self.word, return_tensors="pt",
                           size={"shortest_edge": 480, "longest_edge": 1333})
        out = self.processor.post_process_grounded_object_detection(
            self.model(**x), x["input_ids"], threshold=sure, text_threshold=sure, target_sizes=[picture.shape[:2]])[0]
        return clean(out["boxes"].numpy(), out["scores"].numpy(), picture.shape, .4)


if __name__ == "__main__":
    (DATA / "results").mkdir(parents=True, exist_ok=True)
    for name in sys.argv[1:] or JOBS:
        *when, word = JOBS[name]
        see, rows = Reads(word) if word else Fast(), []
        for i, picture in enumerate(frames(name, *when)):
            boxes, scores = see(picture)
            rows += [[i, *b, s] for b, s in zip(boxes, scores)]
        rows = np.array(rows)
        np.savez_compressed(DATA / f"results/{name}.npz", rows=rows, pictures=i + 1)
        print(f"{name}: {i + 1} pictures, {(rows[:, 5] >= .6).sum()} boxes with a score of 0.6 or more, "
              f"{(rows[:, 5] < .6).sum()} with less", flush=True)
