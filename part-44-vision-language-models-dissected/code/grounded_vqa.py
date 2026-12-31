"""Ask a vision-language model about a picture, and let it answer with exact pixels.

VQA means visual question answering: a picture and a question go in, an answer comes out. "Grounded" means that the answer
also points at the picture: with a point, or with a box. The model is Qwen3-VL-2B-Instruct (Alibaba, Apache License 2.0).

What it needs:   torch, transformers, pillow, and about 10 GB of memory. The first run downloads 4.3 GB.
How to run it:   python grounded_vqa.py photo.jpg "What colour is the car?"
                 python grounded_vqa.py photo.jpg "the red car" --point
                 python grounded_vqa.py photo.jpg "car" --box
What to expect:  the answer in words, or the place in pixels, and a copy of the photo with a mark: answer.jpg
"""
import argparse
import json
import re

import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

NAME = "Qwen/Qwen3-VL-2B-Instruct"
POINT = 'Locate {}. Report the point coordinates in JSON format like this: [{{"point_2d": [x, y], "label": "..."}}]'
BOX = 'Locate every instance that belongs to the following categories: "{}". Report bbox coordinates in JSON format.'


def load(name=NAME):
    """The network, and the processor that cuts pictures into patches and words into tokens."""
    return AutoModelForImageTextToText.from_pretrained(name, dtype=torch.bfloat16).eval(), AutoProcessor.from_pretrained(name)


def prepare(processor, picture, question):
    """One message with a picture and a question becomes token numbers and patches."""
    talk = [{"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": question}]}]
    return processor.apply_chat_template(talk, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")


@torch.inference_mode()
def ask(model, processor, picture, question, longest=160):
    """The answer in words. do_sample=False: always take the most likely next token, so the answer is the same every time."""
    x = prepare(processor, picture, question)
    y = model.generate(**x, max_new_tokens=longest, do_sample=False)
    return processor.decode(y[0, len(x["input_ids"][0]):], skip_special_tokens=True).strip()


def places(answer, key):
    """All points or boxes in the text of an answer. The model counts from 0 to 1000 in both directions."""
    n = 2 if key == "point_2d" else 4
    number = r"\s*(\d+)\s*"
    return [[int(v) for v in found] for found in re.findall(rf'"{key}"\s*:\s*\[{",".join([number] * n)}\]', answer)]


def to_pixels(place, picture):
    """From 0 to 1000 to pixels: the first number of a pair belongs to the width, the second one to the height."""
    return [v / 1000 * (picture.width if k % 2 == 0 else picture.height) for k, v in enumerate(place)]


def mark(picture, found):
    """Draw every point as a ring and every box as a frame."""
    out = picture.copy()
    pen = ImageDraw.Draw(out)
    for p in found:
        box = p if len(p) == 4 else [p[0] - 14, p[1] - 14, p[0] + 14, p[1] + 14]
        (pen.rectangle if len(p) == 4 else pen.ellipse)(box, outline="yellow", width=5)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("photo")
    a.add_argument("question")
    a.add_argument("--point", action="store_true")
    a.add_argument("--box", action="store_true")
    a = a.parse_args()
    photo = Image.open(a.photo).convert("RGB")
    model, processor = load()
    wish = POINT.format(a.question) if a.point else BOX.format(a.question) if a.box else a.question
    answer = ask(model, processor, photo, wish)
    print(answer)
    found = [to_pixels(p, photo) for p in places(answer, "point_2d" if a.point else "bbox_2d")]
    if found:
        print("in pixels:", json.dumps([[round(v) for v in p] for p in found]))
        mark(photo, found).save("answer.jpg")
