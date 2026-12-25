"""How far away is every patch? A linear and an attentive probe for depth, on frozen patch tokens.

What it does : 1. photos of desks, together with the real distance from a depth camera
               2. linear probe: the distance of a patch is a weighted sum of its 384 numbers. One small layer, nothing else
               3. attentive probe: before that, every patch may look at all other patches of the photo once
               4. the test is another room and another camera, which the probes have never seen
What it needs: torch, timm, numpy, opencv-python. Downloads five recordings (6 GB, but stores only 0.6 GB). About 20 minutes
Run          : python code/probe_depth.py
Writes       : data/depth_probe.npz
"""
import numpy as np
import torch
from torch import nn

from dense import DATA, dense, load
from desk import moments

LEARN, TEST = ["freiburg1_desk", "freiburg1_plant", "freiburg1_room", "freiburg2_desk"], "freiburg3_long_office_household"


def tokens(name, side=32):
    """Tokens (photos, patches, 384) and the middle distance inside of every patch in metres. 0 means: not measured."""
    file = DATA / f"depth_{name}.pt"
    if not file.exists():
        model, (list_, _) = load(side=side), moments(name)
        x = torch.stack([dense(model, m["photo"]).flatten(0, 1).half() for m in list_])
        step, z = 480 // side, []
        for m in list_:
            blocks = m["depth"].reshape(side, step, side, step).transpose(0, 2, 1, 3).reshape(side * side, -1)
            z.append([np.median(b[b > 0]) if (b > 0).mean() > 0.5 else 0 for b in blocks])
        torch.save((x, torch.tensor(np.array(z), dtype=torch.float32)), file)
    x, z = torch.load(file)
    return x.float() * 384 ** 0.5, z


class Linear(nn.Module):
    """distance = exp(weights times token plus one number). exp keeps it positive."""

    def __init__(self, width=384):
        super().__init__()
        self.head = nn.Linear(width, 1)

    def forward(self, x):
        return self.head(x)[..., 0]


class Attentive(nn.Module):
    """First one round of attention between all patches, then the same small layer."""

    def __init__(self, width=384, heads=6):
        super().__init__()
        self.norm, self.look, self.head = nn.LayerNorm(width), nn.MultiheadAttention(width, heads, batch_first=True), nn.Linear(width, 1)

    def forward(self, x):
        y = self.norm(x)
        return self.head(x + self.look(y, y, y, need_weights=False)[0])[..., 0]


def train(probe, x, z, steps, rate):
    """The error is the difference of the logarithms: ten percent too far counts the same, near and far."""
    best = torch.optim.AdamW(probe.parameters(), rate, weight_decay=0.05)
    plan = torch.optim.lr_scheduler.OneCycleLR(best, rate, total_steps=steps)
    for _ in range(steps):
        pick = torch.randint(len(x), (8,))
        known = z[pick] > 0
        loss = (probe(x[pick])[known] - z[pick][known].log()).abs().mean()
        best.zero_grad(), loss.backward(), best.step(), plan.step()
    return probe


def judge(log_distance, z):
    """Average error in percent of the real distance, and how many patches are less than a quarter wrong."""
    known = z > 0
    guess, real = log_distance[known].exp(), z[known]
    ratio = torch.maximum(guess / real, real / guess)
    return 100 * ((guess - real).abs() / real).mean().item(), 100 * (ratio < 1.25).float().mean().item()


if __name__ == "__main__":
    parts = [tokens(n) for n in LEARN]
    x, z = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    xt, zt = tokens(TEST)
    print(f"{len(x)} photos for learning, {len(xt)} photos of another room for the test, {x.shape[1]:,} patches per photo")
    middle = z[z > 0].log().median()
    place = torch.stack([torch.where(z[:, i] > 0, z[:, i], torch.nan).nanmedian().nan_to_num(middle.exp().item()) for i in range(z.shape[1])]).log()
    rows = [("always the same distance", middle.expand_as(zt)), ("only the place in the photo", place.expand_as(zt))]
    for name, make, steps, rate in (("linear probe", Linear, 1500, 3e-3), ("attentive probe", Attentive, 600, 5e-4)):
        torch.manual_seed(0)
        probe = train(make(), x, z, steps, rate)
        with torch.no_grad():
            rows.append((f"{name}, {sum(p.numel() for p in probe.parameters()):,} numbers", torch.cat([probe(b) for b in xt.split(8)])))
    for name, guess in rows:
        error, good = judge(guess, zt)
        print(f"{name:<34} average error {error:4.1f} %   less than a quarter wrong: {good:4.1f} %")
    np.savez_compressed(DATA / "depth_probe.npz", real=zt.numpy(), linear=rows[2][1].exp().numpy(), attentive=rows[3][1].exp().numpy())
