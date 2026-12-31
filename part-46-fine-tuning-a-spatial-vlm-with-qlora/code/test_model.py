"""An honest test of the model, with 200 parcels that it has never seen: the form, the place, and yes or no.

  valid         can a computer read the answer?
  kind          is the kind of damage right?
  IoU           overlap of our box and the right box, divided by the area of both together
  false alarms  good parcels that the model calls damaged
  POPE          yes or no questions about things that are there and things that are not there, half and half (Li and others, 2023)

How to run it:   python test_model.py                       our trained notes, data/out/parcels
                 python test_model.py none                  the model before the training
                 python test_model.py parcels_mine          your own notes
                 python test_model.py cells                 60 pictures of blood
                 python test_model.py ask ../data/parcels/00183.jpg "Is there a red sticker in the picture?"
"""
import json
import os
import random
import sys

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoTokenizer

import parcels
from train_adapter import DEVICE, NAME, OUT, core, half, join, load_model, look


@torch.inference_mode()
def answers(model, tok, seen, question, longest=40, batch=16):
    """Ask the same question about many pictures. Always take the best token, until the model says that it is done."""
    end, out = tok.convert_tokens_to_ids(parcels.END), []
    row = tok(parcels.start(question), add_special_tokens=False)["input_ids"]
    for a in range(0, len(seen), batch):
        part = seen[a:a + batch]
        x, past, said, done = join(model, torch.tensor([row] * len(part)).to(DEVICE), part), None, [], torch.zeros(len(part), dtype=torch.bool)
        for _ in range(longest):
            with half():
                o = core(model).model.text_model(inputs_embeds=x, past_key_values=past, use_cache=True)
                past, best = o.past_key_values, core(model).lm_head(o.last_hidden_state[:, -1]).argmax(-1).cpu()
            best[done] = 2
            said.append(best)
            done |= best == end
            if done.all():
                break
            x = core(model).model.text_model.get_input_embeddings()(best.to(DEVICE))[:, None]
        out += [s.strip() for s in tok.batch_decode(torch.stack(said, 1), skip_special_tokens=True)]
    return out


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def read(answer):
    """The answer as a dictionary, or None. It must be JSON, with a kind that we know and a box that is really a box."""
    try:
        said = json.loads(answer)
        box = said.get("box")
        good = box is None or (len(box) == 4 and all(0 <= v <= 99 for v in box) and box[2] > box[0] and box[3] > box[1])
        return said if good and said.get("damage", "none") in parcels.KINDS and (box or said.get("damage") == "none") else None
    except (ValueError, TypeError, AttributeError):
        return None


def score(answer, right):
    """Intersection over union of the box in the answer and the right box."""
    said = (read(answer) or {}).get("box")
    if said is None: return 0.0
    wide = min(said[2], right[2]) - max(said[0], right[0])
    high = min(said[3], right[3]) - max(said[1], right[1])
    overlap = max(0, wide) * max(0, high)
    return overlap / (area(said) + area(right) - overlap)


def pope(model, tok, test, seen):
    """Is there a hole? Is there a red sticker? Half of the questions have the right answer yes, half have no."""
    yes, no = [], []
    for thing in parcels.THINGS:
        for d, a in zip(test, answers(model, tok, seen, parcels.ASK.format(thing), 6)):
            (yes if parcels.is_there(d, thing) else no).append(a.lower())
    n, rng = min(len(yes), len(no)), random.Random(0)
    yes, no = rng.sample(yes, n), rng.sample(no, n)
    return (sum(a.startswith("yes") for a in yes) + sum(a.startswith("no") for a in no)) / (2 * n), sum(a.startswith("yes") for a in yes + no) / (2 * n), 2 * n


def test_parcels(model, tok):
    test = parcels.load("test")
    seen = look(model, [d["file"] for d in test])
    said = answers(model, tok, seen, parcels.INSPECT)
    read_ = [read(a) for a in said]
    hurt, fine = [k for k, d in enumerate(test) if d["kind"]], [k for k, d in enumerate(test) if not d["kind"]]
    iou = np.array([score(said[k], [v * 100 for v in test[k]["damage"]]) for k in hurt])
    print(f"valid answers        {sum(r is not None for r in read_)} of {len(test)}")
    print(f"the right kind       {np.mean([bool(r) and r['damage'] == parcels.KINDS[d['kind']] for r, d in zip(read_, test)]):.1%}")
    print(f"average IoU          {iou.mean():.2f}      IoU of 0.5 or more: {(iou >= .5).mean():.0%}")
    print(f"false alarms         {sum(not (read_[k] and read_[k]['damage'] == 'none') for k in fine)} of {len(fine)} good parcels")
    print(f"missed damage        {sum(bool(read_[k]) and read_[k]['damage'] == 'none' for k in hurt)} of {len(hurt)} damaged parcels")
    right, yes, n = pope(model, tok, test, seen)
    print(f"yes or no (POPE)     {right:.1%} of {n} questions right, the model says yes in {yes:.0%}")
    print("\nsome answers:")
    for k in range(6):
        print("   ", os.path.basename(test[k]["file"]), " right:", parcels.report(test[k]), "\n               said: ", said[k][:90].replace("\n", " "))


def test_cells(model, tok):
    test = parcels.load("test", "cells")
    said = answers(model, tok, look(model, [d["file"] for d in test]), parcels.FIND_CELL, 26)
    iou = np.array([cell_score(a, [v * 100 for v in d["box"]]) for a, d in zip(said, test)])
    print(f"white blood cells: average IoU {iou.mean():.2f}, IoU of 0.5 or more in {(iou >= .5).sum()} of {len(test)} pictures")


def cell_score(answer, right):
    """The same, but these answers have only a box."""
    try:
        return score(json.dumps({"damage": "hole", "box": json.loads(answer)["box"]}), right)
    except (ValueError, TypeError, KeyError):
        return 0.0


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "parcels"
    tok, model = AutoTokenizer.from_pretrained(NAME), load_model(4)
    if name != "none":
        model = PeftModel.from_pretrained(model, os.path.join(OUT, "parcels" if name == "ask" else name))
    model.eval()
    if name == "ask":
        question = sys.argv[3] if len(sys.argv) > 3 else parcels.INSPECT
        print(answers(model, tok, look(model, [os.path.abspath(sys.argv[2])]), question)[0])
    elif name.startswith("cells"):
        test_cells(model, tok)
    else:
        test_parcels(model, tok)
