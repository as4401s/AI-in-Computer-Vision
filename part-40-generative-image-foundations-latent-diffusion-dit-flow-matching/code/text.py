"""text.py : the text encoder. A sentence becomes 512 numbers, with the text half of CLIP (from video 19).

We have calculated all sentences that we need once, and saved them in data/text.npz. So you only need this file for new sentences.

What it needs:   torch, numpy; for new sentences also transformers and the internet (600 MB, MIT License)

  python text.py                                   # which sentences do we have?
  python text.py "a pink butterfly"                # adds a new one
"""
import sys

import numpy as np
import torch

from pictures import DATA, KINDS

FILE, NAME = DATA / "text.npz", "openai/clip-vit-base-patch32"
COLOURS = ["black", "white", "brown", "red", "orange", "yellow", "green", "blue"]


def vectors(sentences):
    """One line of 512 numbers for every sentence."""
    d = np.load(FILE)
    known = {s: v for s, v in zip(d["sentences"], d["vectors"])}
    return torch.from_numpy(np.stack([known[s] for s in sentences])).float()


def ask_clip(sentences):
    from transformers import AutoTokenizer, CLIPTextModelWithProjection
    words, net = AutoTokenizer.from_pretrained(NAME), CLIPTextModelWithProjection.from_pretrained(NAME).eval()
    with torch.no_grad():
        v = net(**words(sentences, padding=True, return_tensors="pt")).text_embeds
    return (v / v.norm(dim=1, keepdim=True) * 512 ** .5).numpy()          # every number is about 1


if __name__ == "__main__":
    new = sys.argv[1:]
    if new == ["all"]:                                                     # how we made the file
        a = lambda s: ("an " if s[0] == "o" else "a ") + s
        new = [f"{a(c)} butterfly" for c in COLOURS] + [f"{a(c)} and {d} butterfly" for c in COLOURS for d in COLOURS if c != d] + [f"a blood cell, {k}" for k in KINDS]
        np.savez_compressed(FILE, sentences=np.array(new), vectors=ask_clip(new).astype(np.float16))
    elif new:
        d = np.load(FILE)
        np.savez_compressed(FILE, sentences=np.append(d["sentences"], new), vectors=np.concatenate([d["vectors"], ask_clip(new).astype(np.float16)]))
    d = np.load(FILE)
    print(len(d["sentences"]), "sentences,", d["vectors"].shape[1], "numbers for each:", " | ".join(d["sentences"][:3]), "...")
    v = vectors(["a blue butterfly", "a black and blue butterfly", "a yellow butterfly", "a blood cell, lymphocyte"])
    near = (v @ v.T / 512).tolist()
    print("how similar to 'a blue butterfly' (1 = the same):", ", ".join(f"{n} {near[0][i]:.2f}" for i, n in enumerate(("a black and blue butterfly", "a yellow butterfly", "a blood cell, lymphocyte"), 1)))
