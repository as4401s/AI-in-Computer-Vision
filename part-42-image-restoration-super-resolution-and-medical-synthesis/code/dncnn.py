"""dncnn.py : a small DnCNN. It does not paint the clean picture. It looks for the noise, and then we take the noise away.

  picture with noise  ->  10 convolutions  ->  the noise       clean picture = picture with noise - the noise

  python dncnn.py clean  4000        learns from pairs: a noisy photo and the clean photo
  python dncnn.py noisy  4000        Noise2Noise: learns from pairs of two noisy photos. It never sees a clean one
  python dncnn.py ct     4000        low-dose CT: a scan with a quarter of the dose, and the same scan with the full dose

What it needs:   torch, numpy. For the training: data/photos.npy (n x 256 x 256 x 3, your own photos, see make_photos.py) or data/ct.npz
What to expect:  about 15 to 50 minutes for 4,000 steps without a graphics card. The trained networks are in data/out
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path(__file__).resolve().parents[1] / "data"


class DnCNN(nn.Module):
    def __init__(self, colours=3, n=48, depth=10):
        super().__init__()
        layers = [nn.Conv2d(colours, n, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(n, n, 3, padding=1, bias=False), nn.BatchNorm2d(n), nn.ReLU()]
        self.layers = nn.Sequential(*layers, nn.Conv2d(n, colours, 3, padding=1))

    def forward(self, x):
        return x - self.layers(x)              # the network finds the noise, and we take it away


def patches(kind, rng, count=32, size=48):
    """Pairs for one training step: what goes in, and what should come out."""
    global STORE
    if kind == "ct":
        i = rng.integers(0, len(STORE["low"]), count)
        y, x = rng.integers(0, 384 - size, (2, count))
        cut = lambda a: np.stack([a[k, r:r + size, c:c + size] for k, r, c in zip(i, y, x)])[:, None].astype(np.float32)
        a, b = cut(STORE["low"]) / 255, cut(STORE["full"]) / 255
    else:
        i, y, x = rng.integers(0, len(STORE), count), *rng.integers(0, 256 - size, (2, count))
        clean = np.stack([STORE[k, r:r + size, c:c + size] for k, r, c in zip(i, y, x)])
        clean = clean.transpose(0, 3, 1, 2).astype(np.float32) / 255
        how_much = rng.uniform(5, 55, (count, 1, 1, 1)) / 255
        a = clean + how_much * rng.standard_normal(clean.shape)
        if kind == "clean":
            b = clean                                                # DnCNN: the clean piece
        else:
            b = clean + how_much * rng.standard_normal(clean.shape)  # Noise2Noise: other noise
    if rng.random() < .5:
        a, b = a[..., ::-1], b[..., ::-1]
    return (torch.from_numpy(np.ascontiguousarray(z)).float() for z in (a, b))


def trained(kind):
    net = DnCNN(1 if kind == "ct" else 3)
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(DATA / "out" / f"dncnn_{kind}.pt", weights_only=True).items()})
    return net.eval()


@torch.no_grad()
def clean_up(net, picture):
    """One picture (height x width, or height x width x 3), from 0 to 1."""
    x = torch.from_numpy(np.ascontiguousarray(picture)).float()
    x = x[None, None] if x.dim() == 2 else x.permute(2, 0, 1)[None]
    y = net(x)[0]
    return (y[0] if y.shape[0] == 1 else y.permute(1, 2, 0)).numpy()


if __name__ == "__main__":
    kind, steps = sys.argv[1], int(sys.argv[2])
    if kind == "ct":
        d = np.load(DATA / "ct.npz")
        STORE = dict(low=d["low"], full=d["full"])
    else:
        STORE = np.load(DATA / "photos.npy")
    torch.manual_seed(0)
    rng, net = np.random.default_rng(0), DnCNN(1 if kind == "ct" else 3).to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=.1)
    print(f"{sum(p.numel() for p in net.parameters()):,} numbers to learn")
    begin, log = time.time(), []
    for step in range(1, steps + 1):
        a, b = patches(kind, rng)
        with torch.autocast("cpu", dtype=torch.bfloat16):  # shorter numbers, faster on new processors
            out = net(a.to(memory_format=torch.channels_last))
        mistake = ((out.float() - b) ** 2).mean()
        opt.zero_grad(), mistake.backward(), opt.step(), plan.step()
        log.append(mistake.item())
        if step % 250 == 0:
            print(f"step {step:5d} {time.time() - begin:5.0f} s   mistake {np.mean(log[-250:]):.6f}", flush=True)
    (DATA / "out").mkdir(exist_ok=True)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, DATA / "out" / f"dncnn_{kind}.pt")
