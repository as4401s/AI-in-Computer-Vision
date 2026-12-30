"""text.py : a sentence as 512 numbers, from the text half of CLIP. All sentences that we need are saved in data/text.npz (from part 40).

What it needs:   torch, numpy
"""
import numpy as np
import torch

from pictures import DATA


def vectors(sentences):
    """One line of 512 numbers for every sentence."""
    d = np.load(DATA / "text.npz")
    known = {s: v for s, v in zip(d["sentences"], d["vectors"])}
    return torch.from_numpy(np.stack([known[s] for s in sentences])).float()
