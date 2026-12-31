"""Read a crumpled shipping label from end to end: one network looks at the whole photo and writes the text (OCR 2.0).

The reader is GOT-OCR 2.0 (StepFun and others, Apache License 2.0, 560 million numbers). It has three parts: an eye that turns the
photo into 256 tokens, a bridge, and a small language model that writes. It needs no graphics card.
A reader never says "I can't read this". So we also check: does the last digit of the box number fit, and how sure was the reader?

What it needs:   torch, transformers, pillow. The first run downloads 1.5 GB (and 4.3 GB more for --json)
How to run it:   python read_label.py ../data/labels/much_00.jpg             the text of the label, and the check
                 python read_label.py page.png --format                      a table or a formula as LaTeX or Markdown
                 python read_label.py ../data/labels/much_00.jpg --json      only the facts, as JSON, written by Qwen3-VL-2B
                 python read_label.py black                                  a black picture. The reader still writes something!
"""
import json
import re
import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

GOT, QWEN = "stepfun-ai/GOT-OCR-2.0-hf", "Qwen/Qwen3-VL-2B-Instruct"
FORM = 'Read this shipping label. Answer only with JSON with the keys "box", "weight_kg" and "to" (name, street, city of the receiver).'


def check_digit(number):
    """The last digit of our box numbers: the digits times 3, 1, 3, 1, ... and then what is missing to the next ten."""
    total = sum(int(d) * (3 if k % 2 == 0 else 1) for k, d in enumerate(number))
    return -total % 10


def fits(number):
    """True if the last digit of a box number fits to the others."""
    return check_digit(number[:-1]) == int(number[-1])


@torch.inference_mode()
def read(model, processor, picture, formatted=False, longest=600):
    """Write one token after the other. Returns the text, and how sure the model was of every token."""
    x = processor(picture, return_tensors="pt", format=formatted)
    y = model.generate(**x, do_sample=False, tokenizer=processor.tokenizer, stop_strings="<|im_end|>", max_new_tokens=longest,
                       output_scores=True, return_dict_in_generate=True)
    text = processor.decode(y.sequences[0, x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return text, [float(s.softmax(-1).max()) for s in y.scores]


@torch.inference_mode()
def facts(picture):
    """Ask a vision-language model for a form instead of the whole text. JSON means: a name and a value, a name and a value."""
    model, processor = AutoModelForImageTextToText.from_pretrained(QWEN, dtype=torch.bfloat16).eval(), AutoProcessor.from_pretrained(QWEN)
    talk = [{"role": "user", "content": [{"type": "image", "image": picture}, {"type": "text", "text": FORM}]}]
    x = processor.apply_chat_template(talk, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    y = model.generate(**x, max_new_tokens=160, do_sample=False)
    answer = processor.decode(y[0, x["input_ids"].shape[1]:], skip_special_tokens=True)
    return json.loads(answer[answer.index("{"):answer.rindex("}") + 1])


if __name__ == "__main__":
    name, options = sys.argv[1], sys.argv[2:]
    photo = Image.new("RGB", (1120, 900)) if name == "black" else Image.open(name).convert("RGB")
    if "--json" in options:
        print(json.dumps(facts(photo.resize((896, 704))), indent=2))
    else:
        text, sure = read(AutoModelForImageTextToText.from_pretrained(GOT, dtype=torch.float32).eval(), AutoProcessor.from_pretrained(GOT),
                          photo, "--format" in options)
        print(text)
        print(f"\nHow sure? The first token: {100 * sure[0]:.0f} %   all tokens, on average: {100 * sum(sure) / len(sure):.0f} %")
        for number in re.findall(r"\b\d{5}\b", text)[-1:]:                                   # the box number is the last one with five digits
            print("box number", number, "- the check digit", "fits" if fits(number) else f"should be {check_digit(number[:-1])}: read it again!")
