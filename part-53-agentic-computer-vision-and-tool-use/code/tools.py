"""
The tools of our detective   (Video 53)

What it does:  five small tools that a vision-language model can ask for: count, read, light, measure, and a talk with the
               model itself. Every tool takes a photo and gives back something that we can check: boxes, numbers, metres.
What it needs: torch, torchvision, transformers, pillow, numpy. The models are downloaded at the first start:
               Qwen3-VL-2B (4.3 GB), RF-DETR nano (120 MB), Depth Anything V2 Metric Indoor Small (100 MB), all Apache 2.0.
               The layers that our own parcel detector has learned lie in ../data/parcels.safetensors (see train_parcels.py).
Run:           you don't start this file, agent.py uses it. To use models from your own folders, set the variables below.
"""
import os
import re
from functools import lru_cache

import numpy as np
import torch
from PIL import Image, ImageFilter
from safetensors.torch import load_file
from torchvision.ops import nms
from transformers import (AutoImageProcessor, AutoModelForDepthEstimation, AutoModelForImageTextToText, AutoProcessor,
                          RfDetrForObjectDetection, RfDetrImageProcessor)
from transformers.utils import logging

logging.set_verbosity_error()               # only tell us about real errors
logging.disable_progress_bar()

TALKER = os.environ.get("TALKER", "Qwen/Qwen3-VL-2B-Instruct")
DETECTOR = os.environ.get("DETECTOR", "Roboflow/rf-detr-nano")
PARCELS = os.environ.get("PARCELS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "../data/parcels.safetensors"))
RULER = os.environ.get("RULER", "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf")
SMALL = 1280                # so wide is the photo that the talker gets to see at once
LABEL = .26                 # a label is 26 centimetres wide


# ---- the talker: it reads words and pictures, and it writes words
@lru_cache(1)
def talker():
    return AutoModelForImageTextToText.from_pretrained(TALKER, dtype=torch.bfloat16).eval(), AutoProcessor.from_pretrained(TALKER)


@torch.inference_mode()
def ask(question, picture=None, longest=60):
    """One question, with or without a picture. We always take the most likely word, so the answer is the same every time."""
    net, processor = talker()
    parts = ([{"type": "image", "image": picture}] if picture is not None else []) + [{"type": "text", "text": question}]
    x = processor.apply_chat_template([{"role": "user", "content": parts}], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    y = net.generate(**x, max_new_tokens=longest, do_sample=False)
    return processor.decode(y[0, len(x["input_ids"][0]):], skip_special_tokens=True).strip()


def smaller(photo, wide=SMALL):
    """The whole photo, made small: this is what "one look" means."""
    return photo if photo.width <= wide else photo.resize((wide, round(photo.height * wide / photo.width)), Image.LANCZOS)


# ---- the magnifying glass for things: a detector, on the whole photo or on parts of it
@lru_cache(2)
def detector(own):
    """RF-DETR nano. With our own layers on top, it knows parcels and labels. Without them, it knows the 80 things of COCO."""
    if not own:
        return RfDetrForObjectDetection.from_pretrained(DETECTOR).eval(), RfDetrImageProcessor.from_pretrained(DETECTOR)
    net = RfDetrForObjectDetection.from_pretrained(DETECTOR, id2label={0: "parcel", 1: "label"}, label2id={"parcel": 0, "label": 1},
                                                   group_detr=3, ignore_mismatched_sizes=True)      # the same numbers as in train_parcels.py
    net.load_state_dict({name: layer.float() for name, layer in load_file(PARCELS).items()}, strict=False)
    return net.eval(), RfDetrImageProcessor.from_pretrained(DETECTOR)


@torch.inference_mode()
def boxes_in(picture, thing, sure=.4):
    """All boxes of one thing in one picture. Parcels and labels: our own detector. Everything else: the 80 things of COCO."""
    net, processor = detector(thing in ("parcel", "label"))
    out = net(**processor(picture, return_tensors="pt"))
    r = processor.post_process_object_detection(out, threshold=sure, target_sizes=[picture.size[::-1]])[0]
    return [(b.tolist(), float(s)) for b, s, k in zip(r["boxes"], r["scores"], r["labels"]) if net.config.id2label[int(k)] == thing]


def parts(photo, zoom, overlap=.3):
    """zoom 1: the whole photo. zoom 2: four parts, zoom 3: nine parts. They overlap, like the tiles in Video 52."""
    w, h = photo.width / (zoom - (zoom - 1) * overlap), photo.height / (zoom - (zoom - 1) * overlap)
    return [(round(i * w * (1 - overlap)), round(j * h * (1 - overlap)), round(i * w * (1 - overlap) + w), round(j * h * (1 - overlap) + h)) for j in range(zoom) for i in range(zoom)]


def find(photo, thing, zoom=1, known=()):
    """Looks for one thing in every part, adds what we already knew, and then keeps every thing only once."""
    B, S = [b for b, _ in known], [s for _, s in known]
    for x0, y0, x1, y1 in parts(photo, zoom):
        edge = .01 * (x1 - x0)
        for b, s in boxes_in(photo.crop((x0, y0, x1, y1)), thing):
            cut = (b[0] < edge and x0 > 0) or (b[1] < edge and y0 > 0) or (b[2] > x1 - x0 - edge and x1 < photo.width - 1) or (b[3] > y1 - y0 - edge and y1 < photo.height - 1)
            if not cut:                     # a thing that is cut by the border of a part is complete in the next part
                B.append([b[0] + x0, b[1] + y0, b[2] + x0, b[3] + y0])
                S.append(s)
    if not B:
        return []
    keep = nms(torch.tensor(B), torch.tensor(S), .5).tolist()
    return [(B[k], S[k]) for k in sorted(keep, key=lambda k: (round(B[k][1] / photo.height * 6), B[k][0]))]


# ---- the magnifying glass for letters
def check_digit(number):
    """The last digit of a parcel number, from the seven before it: times 3, 1, 3, 1, ... and then up to the next full ten."""
    return -sum(int(d) * (1 if i % 2 else 3) for i, d in enumerate(number[:7])) % 10


def is_right(number):
    return len(number) == 8 and check_digit(number) == int(number[7])


def crop(photo, box, more=.08, wide=560):
    """Cut out one box with a small border, and make it big."""
    x, y = (box[2] - box[0]) * more, (box[3] - box[1]) * more
    c = photo.crop((int(box[0] - x), int(box[1] - y), int(box[2] + x), int(box[3] + y)))
    return c.resize((wide, max(28, round(c.height * wide / c.width))), Image.BICUBIC)


def read_number(photo, box):
    return re.sub(r"\D", "", ask("Read the 8-digit number below the barcode. Answer with the digits only.", crop(photo, box), 20))


def read_place(photo, box):
    """The yellow plate below a parcel says where it stands, for example B3."""
    w = box[2] - box[0]
    c = photo.crop((int(box[0] - .9 * w), int(box[3]), int(box[2] + .9 * w), int(box[3] + .17 * photo.height)))
    return ask("What is written on the yellow sign? Answer with one letter and one digit.", c, 8)[:2]


# ---- the lamp
def light(photo, most=60):
    """The lamp: where the surroundings are dark, every pixel is multiplied. In the black corner by up to 60."""
    a = np.asarray(photo).astype(np.float32)
    k = photo.width // 160
    around = Image.fromarray(a.max(2).astype(np.uint8)).resize((160, photo.height // k), Image.BOX).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2))
    around = np.asarray(around.resize(photo.size, Image.BICUBIC)).astype(np.float32)
    return Image.fromarray(np.clip(a * np.clip(200 / (around + 1), 1, most)[..., None], 0, 255).astype(np.uint8))


def dark_part(photo, rows=6, cols=8, limit=14):
    """Is there a part where we can't see anything? Gives its box, or None."""
    g = np.asarray(photo.convert("L").resize((cols * 40, rows * 40), Image.BOX)).reshape(rows, 40, cols, 40).mean((1, 3))
    y, x = np.where(g < limit)
    return None if len(x) == 0 else [x.min() * photo.width / cols, y.min() * photo.height / rows, (x.max() + 1) * photo.width / cols, (y.max() + 1) * photo.height / rows]


# ---- two rulers
@lru_cache(1)
def ruler():
    return AutoModelForDepthEstimation.from_pretrained(RULER).eval(), AutoImageProcessor.from_pretrained(RULER)


@torch.inference_mode()
def depth(photo, wide=960):
    """Metres for every pixel, from one picture, as the network believes it."""
    net, processor = ruler()
    small = smaller(photo, wide)
    d = processor.post_process_depth_estimation(net(**processor(small, return_tensors="pt")), target_sizes=[small.size[::-1]])[0]["predicted_depth"].numpy()
    return lambda box: float(np.median(d[int(box[1] * d.shape[0] / photo.height):int(box[3] * d.shape[0] / photo.height) + 1, int(box[0] * d.shape[1] / photo.width):int(box[2] * d.shape[1] / photo.width) + 1]))


def from_label(box, focal):
    """The second ruler. A label is 26 cm wide. It has so many pixels. So how far away is it? (Video 2)"""
    return focal * LABEL / (box[2] - box[0])
