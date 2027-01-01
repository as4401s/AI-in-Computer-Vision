"""Pictures in, the way out: one small network, in the style of PilotNet (Bojarski and others, 2016).

How to run it:   python end_to_end.py
What you need:   numpy, torch
What it does:    our trained network looks at real pictures of a highway that it has never seen,
                 and says where the driver will go: how far to the side at 10, 20, 30, 40, 50 and 60 metres.

The pictures come from comma2k19 (comma.ai, MIT licence). We trained on 24 minutes and tested on the other minutes,
five times, so that every minute was once in the exam. All 29 minutes together: 1.14 m at 60 metres, and 1.87 m
if you always say "straight on". Here are only some pictures of the first exam, so the numbers are a little different.
"""
import numpy as np
import torch
from torch import nn

SCALE = torch.tensor([0.1, 0.3, 0.6, 1.0, 1.5, 2.0])  # far away, the numbers are larger


class PilotNet(nn.Module):
    """Five layers look, and a few more decide. Altogether 252,746 numbers."""

    def __init__(self, out=6):
        super().__init__()

        def layer(a, b, size, step):
            return [nn.Conv2d(a, b, size, step), nn.BatchNorm2d(b), nn.ELU()]
        self.look = nn.Sequential(*layer(3, 24, 5, 2), *layer(24, 36, 5, 2), *layer(36, 48, 5, 2),
                                  *layer(48, 64, 3, 1), *layer(64, 64, 3, 1))
        self.decide = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 18, 100), nn.ELU(),
                                    nn.Linear(100, 50), nn.ELU(), nn.Linear(50, 10), nn.ELU(), nn.Linear(10, out))

    def forward(self, x):
        return self.decide(self.look(x))


def train(pictures, path, rounds=14, seed=0):
    """How we trained it. pictures: [n, 66, 200, 3], path: [n, 6] metres to the side. About 2 minutes for 24 minutes of driving."""
    torch.manual_seed(seed)
    net, x, y = PilotNet(), torch.from_numpy(pictures).permute(0, 3, 1, 2), torch.from_numpy(path)
    steps = rounds * (len(x) // 64)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
    for _ in range(steps):
        b = torch.randint(len(x), (64,))
        p, t = x[b].float() / 127.5 - 1, y[b].clone()
        p = p * (1 + 0.3 * (torch.rand(len(p), 1, 1, 1) - 0.5)) + 0.3 * (torch.rand(len(p), 1, 1, 1) - 0.5)   # other light
        mirror = torch.rand(len(b)) < 0.5
        p[mirror] = p[mirror].flip(-1)
        t[mirror] *= -1
        loss = nn.functional.smooth_l1_loss(net(p), t / SCALE, beta=0.3)
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
    return net.eval()


if __name__ == "__main__":
    net = PilotNet()
    print(f"{sum(p.numel() for p in net.parameters()):,} numbers")
    saved = torch.load("../data/end_to_end.pt")
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved.items()})
    net.eval()
    data = np.load("../data/highway.npz")
    pictures = torch.from_numpy(data["pictures"]).permute(0, 3, 1, 2).float() / 127.5 - 1
    with torch.no_grad():
        answer = (net(pictures) * SCALE).numpy()
    wrong, straight = abs(answer - data["path"]).mean(0), abs(data["path"]).mean(0)
    print(f"{len(pictures)} pictures that the network has never seen")
    print("metres ahead:          ", "  ".join(f"{d:4d}" for d in (10, 20, 30, 40, 50, 60)))
    print("our network is wrong by", "  ".join(f"{v:4.2f}" for v in wrong), "m")
    print("always straight on:    ", "  ".join(f"{v:4.2f}" for v in straight), "m")
