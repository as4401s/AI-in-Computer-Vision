"""A tiny DINO: a student learns to say what its teacher says, and the teacher is the average of older students.

What it does : trains a small Vision Transformer with two large and four small pieces of every photo (multi-crop),
               with centring and sharpening of the teacher. You can switch them off and watch the collapse
What it needs: torch, numpy, STL-10 (load_stl10.py). Without a graphics card, about half an hour
Run          : python code/tiny_dino.py                 the whole training
               python code/tiny_dino.py 3 no-centring   three minutes without centring
               python code/tiny_dino.py 3 no-sharpening three minutes without sharpening
"""
import copy
import math
import sys

import torch
from torch import nn
from torch.nn import functional as F

from load_stl10 import DATA, names, photos
from small_vit import SmallViT, clock, crops, describe, neighbours

ANSWERS = 1024                                                                 # the teacher can choose between so many answers


class Head(nn.Module):
    """Turns the class token into 1,024 scores."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 64))
        self.last = nn.utils.parametrizations.weight_norm(nn.Linear(64, ANSWERS, bias=False))
        self.last.parametrizations.weight.original0.data.fill_(1)
        self.last.parametrizations.weight.original0.requires_grad = False

    def forward(self, x):
        return self.last(F.normalize(self.body(x), dim=-1))


def dino_loss(student, teacher, center, warm=0.1, cold=0.04):
    """Cross entropy: the student should give the same shares as the teacher, for another piece of the same photo."""
    t = F.softmax((teacher - center) / cold, dim=-1).detach()
    s = F.log_softmax(student / warm, dim=-1)
    return -(t * s).sum(dim=-1).mean()


@torch.no_grad()
def follow(teacher, student, m):
    """The teacher moves a tiny step towards the student."""
    for t, s in zip(teacher.parameters(), student.parameters()):
        t.mul_(m).add_(s, alpha=1 - m)


def sinkhorn(scores, cold=0.05, rounds=3):
    """Sinkhorn-Knopp: make every answer equally popular, and every photo hand out exactly one point."""
    q = torch.exp((scores - scores.max()) / cold)
    for _ in range(rounds):
        q = q / q.sum(dim=0, keepdim=True) / q.shape[1]                        # every answer gets the same number of points
        q = q / q.sum(dim=1, keepdim=True) / q.shape[0]                        # every photo gives the same number of points
    return q * q.shape[0]


def koleo(z):
    """KoLeo: every photo should stay away from its nearest neighbour."""
    z = F.normalize(z, dim=1)
    like = z @ z.T - 2 * torch.eye(len(z))
    nearest = like.argmax(dim=1)
    return -torch.log((z - z[nearest]).norm(dim=1) + 1e-8).mean()


if __name__ == "__main__":
    minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 30
    kind = sys.argv[2] if len(sys.argv) > 2 else "normal"
    cold = 0.04 if kind != "no-sharpening" else 1.0
    torch.manual_seed(0)
    x = torch.from_numpy(photos("unlabeled"))
    student = nn.ModuleDict({"body": SmallViT(), "head": Head()})
    teacher = copy.deepcopy(student).requires_grad_(False)
    center = torch.zeros(ANSWERS)
    step = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], 1e-3, weight_decay=0.05)
    say = lambda net, view: net["head"](net["body"](view)[:, 0])
    start, seen, count, log = clock(), 0, 0, []
    while clock() - start < 60 * minutes:
        for i in torch.randperm(len(x)).split(128)[:-1]:
            done = min(1, (clock() - start) / (60 * minutes))
            step.param_groups[0]["lr"] = 1e-3 * min(1, seen / 10_000) * (0.5 + 0.5 * math.cos(math.pi * done))
            large = [crops(x[i], 64, 0.3, 1.0) for _ in range(2)]
            small = [crops(x[i], 32, 0.05, 0.3) for _ in range(4)]
            with torch.autocast("cpu", torch.bfloat16):
                with torch.no_grad():
                    t = [say(teacher, v).float() for v in large]
                s = [say(student, v).float() for v in large + small]
            pairs = [(a, b) for a in range(6) for b in range(2) if a != b]     # never compare a piece with itself
            loss = sum(dino_loss(s[a], t[b], center, cold=cold) for a, b in pairs) / len(pairs)
            step.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 3.0)
            step.step()
            follow(teacher, student, 1 - (1 - 0.99) * (0.5 + 0.5 * math.cos(math.pi * done)))
            shares = F.softmax((torch.cat(t) - center) / cold, dim=-1)
            unsure = -(shares * torch.log(shares + 1e-12)).sum(dim=-1).mean().item()
            if kind != "no-centring":
                center = 0.9 * center + 0.1 * torch.cat(t).mean(dim=0)
            seen, count = seen + len(i), count + 1
            log.append((count, loss.item(), unsure, shares.argmax(dim=1).unique().numel()))
            if count % 25 == 0:
                c, l, u, k = log[-1]
                print(f"step {c:5d}  {(clock() - start) / 60:5.1f} minutes  loss {l:5.2f}  entropy of the teacher {u:4.2f} (largest {math.log(ANSWERS):.2f})  different answers {k}", flush=True)
            if done == 1:
                break
    torch.save({"body": teacher["body"].state_dict(), "log": log}, DATA.parent / f"tiny_dino_{kind}.pt")
    train_x, test_x = [torch.from_numpy(photos(n)) for n in ("train", "test")]
    train_y, test_y = [torch.from_numpy(names(n)) for n in ("train", "test")]
    print(f"{kind}: 20 nearest neighbours, right for {neighbours(describe(teacher['body'], train_x), train_y, describe(teacher['body'], test_x), test_y):.1f} % of 8,000 photos")
