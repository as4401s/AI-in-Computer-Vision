"""Three detectors that you can ask with words: Grounding DINO, OWLv2 and YOLO-World. All of them answer in the same way.

What it needs:   torch, transformers (tested with version 5.27.1), ultralytics (tested with version 8.4.254), opencv-python
What to expect:  a list of answers for every photo: left, top, right, bottom, certainty, number of the phrase
"""
from pathlib import Path
import cv2
import numpy as np
import torch

DATA = Path(__file__).resolve().parent.parent / "data"


def iou(a, b):
    """Overlap of every box in a with every box in b: shared area divided by the area that both cover together."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    left_top, right_bottom = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    shared = np.prod(np.clip(right_bottom - left_top, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return shared / np.maximum(area(a)[:, None] + area(b)[None] - shared, 1e-9)


def clean_up(answers, limit=.6):
    """Non-maximum suppression: of answers that lie on top of each other, only the surest one stays."""
    kept = []
    for answer in sorted(answers, key=lambda q: -q[4]):
        if not kept or iou([answer[:4]], [k[:4] for k in kept]).max() < limit:
            kept.append(answer)
    return kept


class GroundingDINO:
    """Mixes the words and the photo very early. 172 million parameters."""
    name = "Grounding DINO"

    def __init__(self, model="IDEA-Research/grounding-dino-tiny"):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model).eval()

    def __call__(self, photo, phrases, sure=.25):
        text = ". ".join(phrases) + "."                                    # "a red cup. a spoon."
        x = self.processor(images=photo[:, :, ::-1].copy(), text=text, return_tensors="pt")
        with torch.no_grad():
            out = self.model(**x)
        score = out.logits[0].sigmoid()                                    # 900 answers x 256 word pieces
        dot = self.processor.tokenizer.convert_tokens_to_ids(".")
        piece, n = [-1], 0                                                 # which phrase does each word piece belong to? -1: to none
        for t in x["input_ids"][0].tolist()[1:-1]:
            piece.append(-1 if t == dot else n)
            n += t == dot                                                  # after a dot, the next phrase begins
        piece = torch.tensor(piece)
        per_phrase = torch.stack([score[:, :len(piece)][:, piece == n].max(1).values for n in range(len(phrases))], 1)
        best, which = per_phrase.max(1)
        h, w = photo.shape[:2]
        cx, cy, bw, bh = (out.pred_boxes[0] * torch.tensor([w, h, w, h])).unbind(1)
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        return [[*boxes[i].tolist(), float(best[i]), int(which[i])] for i in torch.where(best > sure)[0].tolist()]


class OWL:
    """A Vision Transformer. Every one of its 3,600 patches may give one box. 155 million parameters."""
    name = "OWLv2"

    def __init__(self, model="google/owlv2-base-patch16-ensemble"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.processor, self.model = Owlv2Processor.from_pretrained(model), Owlv2ForObjectDetection.from_pretrained(model).eval()

    def __call__(self, photo, phrases, sure=.2):
        x = self.processor(text=[phrases], images=photo[:, :, ::-1].copy(), return_tensors="pt")
        with torch.no_grad():
            out = self.model(**x)
        best, which = out.logits[0].sigmoid().max(1)
        side = max(photo.shape[:2])                                        # the photo lies in the corner of a square
        cx, cy, bw, bh = (out.pred_boxes[0] * side).unbind(1)
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        return clean_up([[*boxes[i].tolist(), float(best[i]), int(which[i])] for i in torch.where(best > sure)[0].tolist()])


class YOLOWorld:
    """A fast YOLO that has read the words before: first the words, then the photos. 13 million parameters."""
    name = "YOLO-World"

    def __init__(self, model="yolov8s-worldv2.pt"):
        from ultralytics import YOLOWorld as World
        self.model, self.phrases = World(model), None

    def __call__(self, photo, phrases, sure=.1):
        if phrases != self.phrases:                                        # the text encoder runs only once
            self.model.set_classes(phrases)
            self.phrases = phrases
        r = self.model.predict(photo, imgsz=960, conf=sure, verbose=False)[0].boxes
        return [[*b, s, int(n)] for b, s, n in zip(r.xyxy.tolist(), r.conf.tolist(), r.cls.tolist())]


def draw(photo, answers, phrases, file):
    """Write the boxes and the phrases into a copy of the photo."""
    photo = photo.copy()
    for x0, y0, x1, y1, s, n in answers:
        cv2.rectangle(photo, (int(x0), int(y0)), (int(x1), int(y1)), (60, 210, 255), 3)
        cv2.putText(photo, f"{phrases[int(n)]} {s:.2f}", (int(x0) + 4, max(18, int(y0) + 20)), 0, .6, (60, 210, 255), 2)
    cv2.imwrite(str(file), photo)
