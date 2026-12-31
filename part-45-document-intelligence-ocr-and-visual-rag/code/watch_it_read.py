"""Watch the reader while it reads: which of the 256 picture tokens does the mouth of GOT-OCR 2.0 look at, while it writes a word?

The mouth is a language model. While it writes a token, its attention gives a weight to every picture token. We take the
middle layers (9 to 13 of 24), because they follow the text best, and look at the largest weight. Nobody has told the model to read
in rows. But it does.

What it needs:   torch, transformers, pillow. About one second per token without a graphics card
How to run it:   python watch_it_read.py page.png 150
"""
import sys

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

GOT = "stepfun-ai/GOT-OCR-2.0-hf"


@torch.inference_mode()
def watch(picture, longest):
    """Returns a list of (text token, number of the picture token it looks at, from 0 to 255)."""
    model = AutoModelForImageTextToText.from_pretrained(GOT, dtype=torch.float32, attn_implementation="eager").eval()
    processor = AutoProcessor.from_pretrained(GOT)
    x = processor(picture, return_tensors="pt")
    eyes = (x["input_ids"][0] == model.config.image_token_id).nonzero()[:, 0]                # the places of the 256 picture tokens
    out = model(**x, use_cache=True)
    path = []
    for _ in range(longest):
        token = out.logits[0, -1].argmax()
        if int(token) in (processor.tokenizer.eos_token_id, processor.tokenizer.convert_tokens_to_ids("<|im_end|>")):
            break
        out = model(input_ids=token.view(1, 1), past_key_values=out.past_key_values, use_cache=True, output_attentions=True)
        look = torch.stack([layer[0, :, 0, eyes].mean(0) for layer in out.attentions[9:14]])        # one row for every layer
        path.append((processor.tokenizer.decode([int(token)]), int((look / look.sum(1, keepdim=True)).mean(0).argmax())))
    return path


if __name__ == "__main__":
    path = watch(Image.open(sys.argv[1]).convert("RGB"), int(sys.argv[2]) if len(sys.argv) > 2 else 150)
    for text, place in path:
        print(f"{text!r:18s} row {place // 16 + 1:2d}  column {place % 16 + 1:2d}")
    steps = [b - a for (_, a), (_, b) in zip(path, path[1:])]
    print(f"{100 * sum(s >= 0 for s in steps) / len(steps):.1f} % of all steps go forward, or stay")
