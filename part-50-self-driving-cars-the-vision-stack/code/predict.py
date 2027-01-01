"""What could the others do next? Straight on, one guess, or six possible futures.

How to run it:   python predict.py            (about 3 minutes, it trains four small networks)
What you need:   numpy, torch
What you should see: after 3 seconds, "straight on" is wrong by about 3 metres, one guess by about 2.4 metres,
                 and the best of six futures by about 1 metre.

The data: 13,788 short pieces of real movement from 103 streets (made from PandaSet, Hesai and Scale AI, CC BY 4.0).
Every piece has one second of the past and three seconds of the future, seen from the car or the person itself:
x is straight ahead, y is to the left. One street is never in the lesson and in the exam at the same time.
"""
import numpy as np
import torch
from torch import nn

torch.set_num_threads(2)
data = np.load("../data/tracks.npz")
past = torch.from_numpy(data["past"] / 100).float()                   # [pieces, 11 points, x and y], metres
future = torch.from_numpy(data["future"] / 100).float()               # [pieces, 30 points, x and y]
street, kind = data["street"], data["kind"]                           # kind: 0 = car, 1 = person, 2 = bicycle
what = torch.stack([torch.from_numpy(kind == k).float() for k in range(3)], 1)
seconds = torch.arange(1, 31)[None, :, None] / 10
speed = (past[:, 10] - past[:, 5]) / 0.5                              # metres per second, from the last half second
straight_on = speed[:, None] * seconds                                # the simplest guess of all
seen = torch.cat([past.flatten(1) / 10, torch.from_numpy(data["speed"])[:, None] / 10, what], 1)


class Futures(nn.Module):
    """Sees one second and draws several possible futures, and says how likely each of them is."""

    def __init__(self, how_many, width=128):
        super().__init__()
        self.how_many = how_many
        self.think = nn.Sequential(nn.Linear(seen.shape[1], width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                   nn.Linear(width, width), nn.ReLU())
        self.curve = nn.Linear(width, how_many * 6)
        self.likely = nn.Linear(width, how_many)
        nn.init.normal_(self.curve.weight, 0, 0.01)

    def forward(self, x, guess):
        h = self.think(x)
        c = self.curve(h).view(-1, self.how_many, 3, 2)
        t = seconds[None]                                             # a smooth curve on top of "straight on"
        return guess[:, None] + c[:, :, 0:1] * t + c[:, :, 1:2] * t ** 2 + c[:, :, 2:3] * t ** 3, self.likely(h)


def train_and_test(seed, how_many):
    """Learns from 78 streets, and gives its futures for the other 25."""
    exam_streets = set(np.random.default_rng(seed).permutation(103)[:25])
    exam = torch.from_numpy(np.array([s in exam_streets for s in street]))
    lesson = (~exam).nonzero()[:, 0]
    torch.manual_seed(seed)
    net = Futures(how_many)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    steps = 40 * len(lesson) // 128
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
    for i in range(steps):
        b = lesson[torch.randint(len(lesson), (128,))]
        x, truth, guess = seen[b].clone(), future[b].clone(), straight_on[b].clone()
        if torch.rand(1) < 0.5:                                       # the same street in a mirror
            x[:, 1:22:2] *= -1
            truth[..., 1] *= -1
            guess[..., 1] *= -1
        ways, likely = net(x, guess)
        wrong = (torch.linalg.norm(ways - truth[:, None], dim=-1).mean(-1)
                 + torch.linalg.norm(ways[:, :, -1] - truth[:, None, -1], dim=-1) * 0.5)
        best = wrong.argmin(1)                                        # only the best of the six has to learn
        share = max(0.0, 1 - i / (steps * 0.3)) if how_many > 1 else 0   # at the beginning, all of them learn a little
        loss = ((1 - share) * wrong[torch.arange(len(b)), best] + share * wrong.mean(1)).mean()
        loss = loss + 0.5 * nn.functional.cross_entropy(likely, best)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    with torch.no_grad():
        return exam, net.eval()(seen[exam], straight_on[exam])[0]


def at_the_end(ways, truth):
    """How many metres are between the guess and the truth after 3 seconds?"""
    return torch.linalg.norm(ways[..., -1, :] - truth[..., -1, :], dim=-1)


if __name__ == "__main__":
    for seed in range(2):
        for how_many in (1, 6):
            exam, ways = train_and_test(seed, how_many)
            car = torch.from_numpy(kind)[exam] == 0
            truth, simple = future[exam][car], straight_on[exam][car]
            if how_many == 1:
                after_1 = torch.linalg.norm(simple[:, 9] - truth[:, 9], dim=-1).mean()
                print(f"round {seed + 1}, {int(car.sum())} pieces of cars")
                print(f"  straight on, after 1 second:    {after_1:.2f} m")
                print(f"  straight on, after 3 seconds:   {at_the_end(simple, truth).mean():.1f} m")
                print(f"  one guess, after 3 seconds:     {at_the_end(ways[car][:, 0], truth).mean():.1f} m", flush=True)
            else:
                best = at_the_end(ways[car], truth[:, None]).min(1)[0]
                print(f"  the best of six futures:        {best.mean():.1f} m", flush=True)
