"""world_model.py : a small world model that predicts in the latent space, and never paints a pixel.

  now (a picture)  -> encoder -> z            128 numbers
  z + a move       -> predictor -> next z     the same 128 numbers, one step later

  python world_model.py table 6000     learns from random play on the table, and writes data/out/table.pt
  python world_model.py road 6000      learns from random driving on the street, and writes data/out/road.pt

  python world_model.py paint table    only the painter learns on, so that we can see the dreams more clearly

Add --fast on a processor that is quick with half precision.
What it needs:   torch, numpy. Without a graphics card about one hour each. The trained networks are in data/out
"""
import importlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent.parent
D, STEPS = 128, 8                    # 128 numbers for one moment, and 8 steps into the future while it learns


class Encoder(nn.Module):
    """a picture of 64 x 64 pixels -> 128 numbers"""

    def __init__(self, ch=3):
        super().__init__()
        c = [ch, 32, 64, 128, 192]
        self.net = nn.Sequential(*[m for i in range(4) for m in (nn.Conv2d(c[i], c[i + 1], 4, 2, 1), nn.GroupNorm(8, c[i + 1]), nn.SiLU())], nn.Flatten(), nn.Linear(192 * 16, 512), nn.SiLU(), nn.Linear(512, D))

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    """z now + the move -> z one step later. It learns only the change."""

    def __init__(self, a=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D + a, 512), nn.LayerNorm(512), nn.SiLU(), nn.Linear(512, 512), nn.LayerNorm(512), nn.SiLU(), nn.Linear(512, D))

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a], -1))


class Decoder(nn.Module):
    """only for us: it paints what the 128 numbers mean. The world model never uses it, and never learns from it."""

    def __init__(self, ch=3):
        super().__init__()
        self.first = nn.Linear(D, 192 * 16)
        c = [192, 128, 64, 32]
        self.net = nn.Sequential(*[m for i in range(3) for m in (nn.ConvTranspose2d(c[i], c[i + 1], 4, 2, 1), nn.GroupNorm(8, c[i + 1]), nn.SiLU())], nn.ConvTranspose2d(32, ch, 4, 2, 1))

    def forward(self, z):
        return self.net(self.first(z).view(-1, 192, 4, 4))


class Reader(nn.Module):
    """a small network that asks only one thing: does this latent look like a crash?"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(D, 128), nn.SiLU(), nn.Linear(128, 1))

    def forward(self, z):
        return self.net(z)


def spread(z):
    """the rule against cheating: every one of the 128 numbers has to change from picture to picture, and two numbers must not say the same"""
    z = z - z.mean(0)
    small = F.relu(1 - z.std(0)).mean()
    c = (z.T @ z) / (len(z) - 1)
    same = (c - torch.diag(torch.diag(c))).pow(2).sum() / D
    return small, same


def train(name, steps, films=32, fast=False):
    world = importlib.import_module(name + "_world")
    a = getattr(world, "ACTIONS", 2)                             # how many numbers describe one move
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    ch = world.play(1, 1, rng)[0].shape[-1]                      # 3 colours, or 6 if the network sees two pictures
    enc, pre, dec, crash = Encoder(ch), Predictor(a), Decoder(), Reader()
    parts = [enc, pre, dec, crash]
    opt = torch.optim.AdamW([p for m in parts for p in m.parameters()], 1e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.05)
    t0 = time.time()
    for i in range(steps):
        x, act, states = world.play(films, STEPS, rng)
        x, act = torch.from_numpy(x).permute(0, 1, 4, 2, 3), torch.from_numpy(act)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=fast):
            z = enc(x.flatten(0, 1) * 2 - 1)
            paint = dec(z.detach()[i % 3::3])                    # .detach(): the painter cannot change the world model
        z = z.float()
        true = z.view(films, STEPS + 1, D)
        h, loss, dream = true[:, 0], 0, []
        for t in range(STEPS):                                   # a chain: every prediction starts from the prediction before
            h = pre(h, act[:, t])
            loss = loss + (h - true[:, t + 1]).pow(2).mean() / STEPS
            dream.append(h)
        small, same = spread(z)
        painter = F.mse_loss(paint.float(), x.flatten(0, 1)[i % 3::3, :3])
        total = loss + small + 0.04 * same + painter
        if hasattr(world, "crash"):                              # is it a crash? The encoder learns from this question, too.
            label = torch.from_numpy(world.crash(states.reshape(-1, states.shape[-1]))).float().view(films, -1)     # Without it,
            for q, y in ((true, label), (torch.stack(dream, 1), label[:, 1:])):     # it forgets the ball: the car is easier to predict
                total = total + F.binary_cross_entropy_with_logits(crash(q)[..., 0], y)
        opt.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_([*enc.parameters(), *pre.parameters()], 1.0)
        opt.step()
        plan.step()
        if i % 250 == 0 or i == steps - 1:
            print(f"step {i:5d}   prediction {loss.item():.4f}   spread {small.item():.3f}   same {same.item():.2f}   painter {painter.item():.4f}   {time.time() - t0:.0f} s", flush=True)
            torch.save({k: m.state_dict() for k, m in zip(("enc", "pre", "dec", "crash"), parts)}, HERE / f"data/out/{name}.pt")


def paint(name, steps=2000, fast=False, films=6, far=12):
    """the encoder and the predictor stay as they are. Only the painter learns on: from real latents, and from latents in a dream"""
    world = importlib.import_module(name + "_world")
    enc, pre, dec, _ = load(name)
    opt = torch.optim.AdamW(dec.train().parameters(), 1e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps, pct_start=0.05)
    rng = np.random.default_rng(1)
    for i in range(steps):
        x, act, _ = world.play(films, far, rng)
        x, act = torch.from_numpy(x).permute(0, 1, 4, 2, 3), torch.from_numpy(act)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=fast):
            if i % 2:
                z = enc(x.flatten(0, 1) * 2 - 1).float()         # with open eyes: every picture
            else:
                z = [enc(x[:, 0] * 2 - 1).float()]               # with closed eyes: only the first picture, then the predictor
                for t in range(far):
                    z.append(pre(z[-1], act[:, t]).float())
                z = torch.stack(z, 1).flatten(0, 1)
        x = x.flatten(0, 1)[:, :3]
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=fast):
            y = dec(z)
        moving = (x - x.median(0).values).abs().amax(1, keepdim=True) > 0.1       # the small things that move
        loss = ((y.float() - x).pow(2) * (1 + 15 * moving)).mean()                # count 16 times
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        if i % 250 == 0 or i == steps - 1:
            print(f"painter, step {i:5d}   weighted mistake {loss.item():.4f}", flush=True)
    w = torch.load(HERE / f"data/out/{name}.pt", weights_only=True)
    w["dec"] = dec.state_dict()
    torch.save(w, HERE / f"data/out/{name}.pt")


def load(name):
    w = torch.load(HERE / f"data/out/{name}.pt", weights_only=True)
    ch, a = w["enc"]["net.0.weight"].shape[1], w["pre"]["net.0.weight"].shape[1] - D
    parts = [Encoder(ch), Predictor(a), Decoder(), Reader()]
    for k, m in zip(("enc", "pre", "dec", "crash"), parts):
        m.load_state_dict(w[k])
        m.eval()
    return parts


if __name__ == "__main__":
    words = [w for w in sys.argv[1:] if w != "--fast"]
    (HERE / "data/out").mkdir(parents=True, exist_ok=True)
    n = lambda m: f"{sum(p.numel() for p in m.parameters()):,}"
    print("encoder", n(Encoder()), " predictor", n(Predictor()), " numbers to learn")
    if words[:1] == ["paint"]:
        paint(words[1], fast="--fast" in sys.argv)
        sys.exit()
    train(words[0] if words else "table", int(words[1]) if len(words) > 1 else 6000, fast="--fast" in sys.argv)
