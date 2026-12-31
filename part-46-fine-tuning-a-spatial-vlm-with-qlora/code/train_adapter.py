"""Teach a small vision-language model our own task with QLoRA: a frozen model with four bits, and small notes next to it.

The model is SmolVLM-256M (Hugging Face, Apache 2.0). Its eye stays as it is, so every picture goes through the eye only once, and
we save what it says. Then we train only the notes: rank 8, in the bridge and in all 30 layers of the language part.

What it needs:   torch, transformers, peft, bitsandbytes, pillow. 0.5 GB for the model. About 8 GB of memory. No graphics card.
How to run it:   python train_adapter.py                      2,400 steps, writes data/out/parcels_mine (ours is already in data/out/parcels)
                 python train_adapter.py --bits 32            the same with a model that is not packed
                 python train_adapter.py --only-damaged       the mistake of the video: no good parcels in the training
                 python train_adapter.py --task cells         new notes for the same model: white blood cells
                 python train_adapter.py --first-try          the first try of the video: few places, no extra weight, only 480 steps
                 python train_adapter.py --steps 40           only to see if everything works
"""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

import parcels

NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"
OUT = os.path.join(parcels.DATA, "out")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# 16-bit numbers are faster on a graphics card, and on newer processors that have a special part for them
FAST = DEVICE == "cuda" or getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)()
TYPE = torch.bfloat16 if FAST else torch.float32
half = lambda: torch.autocast(DEVICE, torch.bfloat16, enabled=FAST)

# where do the notes go? All seven tables of every layer of the language part, and the bridge. Not the eye.
PLACES = r".*(text_model.*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|connector.*proj)$"


def load_model(bits=4):
    """The frozen model. With four bits: NF4 and double quantisation. The eye and the last layer stay as they are."""
    if bits == 32:
        return AutoModelForImageTextToText.from_pretrained(NAME, dtype=torch.float32).to(DEVICE)
    small_print = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=TYPE,
        llm_int8_skip_modules=["model.vision_model", "lm_head"])
    model = AutoModelForImageTextToText.from_pretrained(
        NAME, quantization_config=small_print, dtype=torch.float32)
    return model


def add_notes(model):
    """LoRA: next to every table in PLACES there are now two thin ones, and only they learn."""
    model.requires_grad_(False)
    notes = LoraConfig(
        r=8, lora_alpha=16,
        target_modules=PLACES)
    model = get_peft_model(model, notes)
    return model


def core(model):
    """The model itself, without the wrapper of PEFT."""
    return model.base_model.model if hasattr(model, "peft_config") else model


def pixels(files, turn=None):
    """Pictures as numbers from -1 to 1, 512 x 512. turn = 0, 1, 2: as it is, mirrored, or upside down."""
    out = []
    for k, f in enumerate(files):
        im = Image.open(os.path.join(parcels.DATA, f)).convert("RGB").resize((512, 512))
        t = turn[k] if turn else 0
        im = im if t == 0 else im.transpose(Image.FLIP_LEFT_RIGHT) if t == 1 else im.transpose(Image.ROTATE_180)
        out.append(torch.from_numpy(np.asarray(im, np.float32) / 127.5 - 1).permute(2, 0, 1))
    return torch.stack(out)


@torch.inference_mode()
def look(model, files, turn=None, batch=8):
    """The frozen eye looks at every picture once: 1024 patches with 768 numbers each. We keep them with 16 bits."""
    eye, out, t0 = core(model).model.vision_model.eval(), [], time.time()
    for a in range(0, len(files), batch):
        x = pixels(files[a:a + batch], turn[a:a + batch] if turn else None).to(DEVICE)
        with half():
            out.append(eye(pixel_values=x).last_hidden_state.half().cpu())
        if a % (batch * 20) == 0:
            print(f"    the eye has seen {a + len(x)} of {len(files)} pictures, {time.time() - t0:.0f} s", flush=True)
    return torch.cat(out)


def join(model, tokens, seen):
    """Words and picture in one row: the bridge turns the picture into 64 tokens, and they take the places of <image>."""
    m = core(model)
    words = m.model.text_model.get_input_embeddings()(tokens)
    picture = m.model.connector(seen.to(DEVICE).float())
    here = (tokens == m.config.image_token_id)[..., None]
    return words.masked_scatter(here, picture.reshape(-1, picture.shape[-1]).to(words.dtype))


def pad(rows):
    """Conversations have different lengths, so we fill the short ones up."""
    n = max(len(t) for t, _ in rows)
    tokens, learn, mask = torch.full((len(rows), n), 2), torch.full((len(rows), n), -100), torch.zeros(len(rows), n, dtype=torch.long)
    for k, (t, l) in enumerate(rows):
        tokens[k, :len(t)], learn[k, :len(l)], mask[k, :len(t)] = torch.tensor(t), torch.tensor(l), 1
    return tokens.to(DEVICE), learn.to(DEVICE), mask.to(DEVICE)


def loss_of(model, rows, seen, digits, times=3.0):
    """How surprised is the model by the right answers? Only the tokens of the answers count, and a digit counts three times:
    the words are easy, but the places are hard. Gives back the loss, and the loss of the digits and of the words alone."""
    tokens, learn, mask = pad(rows)
    m = core(model)
    with half():
        hidden = m.model.text_model(inputs_embeds=join(model, tokens, seen), attention_mask=mask, use_cache=False).last_hidden_state
        count = learn[:, 1:] != -100
        guess = m.lm_head(hidden[:, :-1][count])
    right = learn[:, 1:][count]
    each = torch.nn.functional.cross_entropy(guess.float(), right, reduction="none")
    digit = torch.isin(right, digits)
    weight = torch.where(digit, times, 1.0)
    return (each * weight).sum() / weight.sum(), each[digit].mean().item(), each[~digit].mean().item()


def examples_for(o, rng):
    """A list of (picture, how to turn it, function that makes a conversation)."""
    if o.task == "cells":                                       # 284 pictures of blood, also mirrored and upside down
        out = []
        for d in parcels.load("train", "cells"):
            x1, y1, x2, y2 = d["box"]
            for turn, box in enumerate(([x1, y1, x2, y2], [1 - x2, y1, 1 - x1, y2], [1 - x2, 1 - y2, 1 - x1, 1 - y1])):
                out.append((d["file"], turn, lambda b=box: [(parcels.FIND_CELL, json.dumps({"box": parcels.whole(b)}))]))
        return out
    good = [d for d in parcels.load("train") if d["kind"] or not o.only_damaged]
    if o.first_try:                                             # three questions, and only one or two of them ask for a place
        return [(d["file"], 0, lambda d=d: parcels.first_conversation(d, rng)) for d in good]
    return [(d["file"], 0, lambda d=d: parcels.conversation(d, rng)) for d in good] + [(d["file"], 1, lambda d=d: parcels.conversation(parcels.mirror(d), rng)) for d in good]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="parcels", choices=["parcels", "cells"])
    p.add_argument("--bits", type=int, default=4, choices=[4, 32])
    p.add_argument("--only-damaged", action="store_true")
    p.add_argument("--first-try", action="store_true")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--name", default="")
    o = p.parse_args()
    steps = o.steps or (1200 if o.task == "cells" else 480 if o.first_try else 2400)
    name = o.name or (o.task + ("_32" if o.bits == 32 else "") + ("_only_damaged" if o.only_damaged else "") + ("_first_try" if o.first_try else "") + "_mine")
    torch.manual_seed(0)
    rng, tok, model = random.Random(0), AutoTokenizer.from_pretrained(NAME), load_model(o.bits)
    digits = torch.tensor(tok.convert_tokens_to_ids(list("0123456789"))).to(DEVICE)
    print(f"the frozen model needs {model.get_memory_footprint() / 1e6:.0f} MB")

    examples = examples_for(o, rng)
    if steps < 60:                                              # a short try needs only a few pictures
        examples = rng.sample(examples, min(len(examples), steps * 8))
    seen = look(model, [f for f, _, _ in examples], [t for _, t, _ in examples])

    model = add_notes(model)
    model.print_trainable_parameters()
    weights = [w for w in model.parameters() if w.requires_grad]
    opt = torch.optim.AdamW(weights, 2e-3, weight_decay=0.0)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps, pct_start=.05)
    history, order, t0 = [], [], time.time()
    model.train()
    for step in range(steps):
        if len(order) < 8:                                      # all pictures once, in a new order
            again = list(range(len(examples)))
            rng.shuffle(again)
            order += again
        pick = [order.pop() for _ in range(8)]
        rows = [parcels.encode(tok, examples[i][2]()) for i in pick]
        loss, numbers, words = loss_of(model, rows, seen[pick], digits, 1.0 if o.first_try else 3.0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        opt.step(), plan.step(), opt.zero_grad()
        history.append((round(numbers, 4), round(words, 4)))
        if step % 20 == 19:
            n, w = np.mean(history[-20:], 0)
            print(f"step {step + 1:5d}   loss of the numbers {n:.3f}   of the words {w:.3f}   {time.time() - t0:.0f} s", flush=True)
    model.save_pretrained(os.path.join(OUT, name))
    with open(os.path.join(OUT, name, "loss.json"), "w") as f:
        json.dump(history, f)
    print("the notes are in", os.path.join("data", "out", name))


if __name__ == "__main__":
    main()
