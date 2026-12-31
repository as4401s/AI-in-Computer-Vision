"""Two looks inside the model while it answers: how sure is it about every token, and which part of the picture does it look at?

What it needs:   torch, transformers, pillow, numpy, and a photo (see grounded_vqa.py)
How to run it:   python where_it_looks.py photo.jpg "What colour is the car? Answer with one word."
What to expect:  the five most likely tokens for every step, and look.jpg: bright means that the model looks there
"""
import sys

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from grounded_vqa import NAME, prepare


@torch.inference_mode()
def look(model, processor, picture, question, longest=40):
    """Returns the tokens of the answer. For each one: the five best candidates, and a map of the picture (rows x columns)."""
    x = prepare(processor, picture, question)
    start = x["input_ids"].shape[1]
    y = model.generate(**x, max_new_tokens=longest, do_sample=False)
    x["input_ids"], x["attention_mask"] = y, torch.ones_like(y)                     # the question and the answer in one piece
    if "mm_token_type_ids" in x:
        x["mm_token_type_ids"] = torch.nn.functional.pad(x["mm_token_type_ids"], (0, y.shape[1] - start))
    out = model(**x, output_attentions=True)
    _, rows, columns = (x["image_grid_thw"][0]).tolist()
    seen = (y[0] == model.config.image_token_id).nonzero()[:, 0]                    # the places of the picture tokens in the row
    weight = torch.stack([a[0].float().mean(0)[:, seen] for a in out.attentions[10:24]]).mean(0)   # layers 11 to 24, all heads
    steps = []
    for k in range(start, y.shape[1]):
        best = out.logits[0, k - 1].float().softmax(-1).topk(5)                     # the token before says what comes next
        steps.append(dict(token=processor.tokenizer.decode(y[0, k]), map=weight[k - 1].reshape(rows // 2, columns // 2).numpy(),
                          best=[(processor.tokenizer.decode(i), round(p.item(), 4)) for i, p in zip(best.indices, best.values)]))
    return steps


if __name__ == "__main__":
    model = AutoModelForImageTextToText.from_pretrained(NAME, dtype=torch.bfloat16, attn_implementation="eager").eval()
    photo = Image.open(sys.argv[1]).convert("RGB")
    steps = look(model, AutoProcessor.from_pretrained(NAME), photo, sys.argv[2])
    for s in steps:
        print(f"{s['token']!r:14}", "  ".join(f"{w!r} {100 * p:.1f}%" for w, p in s["best"]))
    m = steps[0]["map"]
    m = np.clip(m / np.sort(m.ravel())[-4], 0, 1)                                   # a few picture tokens are always very bright
    light = Image.fromarray((m * 255).astype(np.uint8)).resize(photo.size, Image.BICUBIC)
    Image.composite(photo, photo.point(lambda v: v * 0.25), light).save("look.jpg")
