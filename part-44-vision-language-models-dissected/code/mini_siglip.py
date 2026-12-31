"""mini_siglip.py : two small encoders learn which picture belongs to which sentence, with the pairwise sigmoid loss.

  python mini_siglip.py train 1500    learns from parcels (shelf_world.py). About two minutes without a graphics card
  python mini_siglip.py table 8       eight new pictures and their eight sentences: all 64 answers of the trained network

One picture shows one parcel, and the sentence says its colour and its shape: 6 x 3 = 18 sentences. What it needs:   torch, numpy, pillow
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mini_vlm import ID, VisionEncoder
from shelf_world import HERE, picture

FILE = HERE / "data/out/mini_siglip.pt"


def siglip_loss(images, texts, log_t, bias):
    """images [n, d] and texts [n, d] have length 1; row k of both belongs together. Every one of the n x n pairs is a yes-or-no question."""
    logits = images @ texts.T * log_t.exp() + bias                         # how well does picture i fit to sentence j?
    z = 2 * torch.eye(len(images)) - 1                                     # +1 for a pair that belongs together, -1 for all others
    return -F.logsigmoid(z * logits).sum() / len(images)


class TwoTowers(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.see, self.out = VisionEncoder(), nn.Linear(128, width)
        self.words = nn.Embedding(len(ID), 64)
        self.read = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, width))
        self.log_t, self.bias = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32)), nn.Parameter(torch.tensor(-10.0))

    def forward(self, pictures, words):
        a = F.normalize(self.out(self.see(pictures).mean(1)), dim=-1)      # picture -> 64 numbers, length 1
        b = F.normalize(self.read(self.words(words).flatten(1)), dim=-1)   # colour and shape -> 64 numbers, length 1
        return a, b


def batch(rng, n):
    """n pictures with n different parcels, and their words"""
    seen = {}
    while len(seen) < n:                                                   # draw parcels until n different ones are there
        im, found = picture(rng, 1)
        seen.setdefault(found[0][:2], im)
    pictures = torch.from_numpy(np.stack(list(seen.values()))).permute(0, 3, 1, 2) * 2 - 1
    return pictures, torch.tensor([[ID[w] for w in name] for name in seen])


def table(net, n=8, seed=77):
    """the answers for n new pictures and n sentences, from 0 to 1"""
    x, words = batch(np.random.default_rng(seed), n)
    with torch.no_grad():
        a, b = net(x, words)
        return x, words, torch.sigmoid(a @ b.T * net.log_t.exp() + net.bias)


if __name__ == "__main__":
    torch.manual_seed(0)
    net, seen = TwoTowers(), {}
    if sys.argv[1] == "train":
        steps, rng, t0 = int(sys.argv[2]), np.random.default_rng(0), time.time()
        opt = torch.optim.AdamW(net.parameters(), 5e-4)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, steps, pct_start=0.1)
        for i in range(steps + 1):
            if i % 25 == 0 or i == steps:
                seen[i] = table(net)[2].tolist()                           # the table after every 25 steps, for the film
            if i == steps:
                break
            x, words = batch(rng, 16)
            loss = siglip_loss(*net(x, words), net.log_t, net.bias)
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
            if i % 100 == 0:
                print(f"step {i:5d}   loss {loss.item():.3f}   t {net.log_t.exp().item():.1f}   b {net.bias.item():.1f}   {time.time() - t0:.0f} s", flush=True)
        torch.save(net.state_dict(), FILE)
        (FILE.with_suffix(".json")).write_text(json.dumps(seen))
    else:
        net.load_state_dict(torch.load(FILE, weights_only=True))
        _, words, p = table(net, int(sys.argv[2]))
        back = {v: k for k, v in ID.items()}
        for row, w in zip(p, words):
            print(f"{back[int(w[0])]:7s}{back[int(w[1])]:5s}", " ".join(f"{v:.2f}" for v in row))
        rng, right = np.random.default_rng(5), 0
        for _ in range(30):                                                # 30 x 16 new pictures: is the right sentence on top?
            x, words = batch(rng, 16)
            with torch.no_grad():
                a, b = net(x, words)
            right += int(((a @ b.T).argmax(1) == torch.arange(16)).sum())
        print(f"{right} of {30 * 16} new pictures find their own sentence")
