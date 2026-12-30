"""kspace.py : a fast MRI scan. We measure only a part of the lines, and a network fills in the rest.

  1. An MRI scanner does not measure pixels. It measures waves, and the table of all waves is called k-space.
  2. With all lines, one inverse Fourier transform gives the picture. With every fourth line, it takes a quarter of the time, but the picture has ghosts.
  3. The unrolled network repeats two steps: a small network cleans the picture, and then we put the measured lines back, exactly as they were.

  python kspace.py                 the toy: masks, ghosts, and the step that puts the measured lines back
  python kspace.py train 4 2500    trains the unrolled network for a scan that is 4 times as fast
  python kspace.py test            all networks on people that they have never seen
  python kspace.py spot            a small bright spot: does it survive?

We calculate the k-space from finished pictures. A real scanner has many coils, and noise in every one of them.

What it needs:   torch, numpy, data/mri.npz (in this folder)
What to expect:  20 to 60 minutes for 2,500 steps without a graphics card
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

DATA = Path(__file__).resolve().parents[1] / "data"
SIZE = 192


def to_k(picture):
    """From the picture to the waves. The slow waves are in the middle."""
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(picture, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def to_picture(k):
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(k, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def lines(faster, rng, size=SIZE):
    """Which lines do we measure? All in the middle, because the slow waves carry the most, and some of the others by chance."""
    middle = {4: 16, 8: 8}[faster]
    m = np.zeros(size, bool)
    m[size // 2 - middle // 2:size // 2 + middle // 2] = True
    rest = np.flatnonzero(~m)
    m[rng.choice(rest, size // faster - middle, replace=False)] = True
    return torch.from_numpy(m)[:, None]


def put_back(k, measured, mask):
    """Data consistency: where we have measured, the measurement wins."""
    return torch.where(mask, measured, k)


class Cleaner(nn.Module):
    """A small network for one repeat. A complex number has two parts, so there are two channels."""
    def __init__(self, n=24):
        super().__init__()
        c = lambda a, b: nn.Conv2d(a, b, 3, padding=1)
        self.down = nn.Sequential(c(2, n), nn.ReLU(), c(n, n), nn.ReLU())
        self.low = nn.Sequential(nn.Conv2d(n, 2 * n, 3, 2, 1), nn.ReLU(), c(2 * n, 2 * n), nn.ReLU(), nn.Conv2d(2 * n, 2 * n, 3, padding=2, dilation=2), nn.ReLU(), nn.ConvTranspose2d(2 * n, n, 2, 2), nn.ReLU())
        self.last = nn.Sequential(c(n, n), nn.ReLU(), c(n, 2))
        nn.init.zeros_(self.last[-1].weight), nn.init.zeros_(self.last[-1].bias)

    def forward(self, picture):
        x = torch.stack([picture.real, picture.imag], 1)
        y = self.down(x)
        y = self.last(y + self.low(y))
        y = y.float()
        return picture + torch.complex(y[:, 0], y[:, 1])


class Unrolled(nn.Module):
    def __init__(self, repeats=4):
        super().__init__()
        self.cleaners = nn.ModuleList([Cleaner() for _ in range(repeats)])

    def forward(self, measured, mask):
        picture, self.seen = to_picture(measured), []
        for clean in self.cleaners:
            picture = clean(picture)                                       # step 1: the network cleans
            picture = to_picture(put_back(to_k(picture), measured, mask))  # step 2: the lines come back
            self.seen.append(picture.detach().abs())                       # we keep every step
        return picture.abs()


def people(train):
    """Slices of 26 people. The last four are only for the test."""
    d = np.load(DATA / "mri.npz")
    x = d["x"][:, 16:-16, 16:-16].astype(np.float32) / 255 * 1.3
    test = d["person"] >= 22
    return torch.from_numpy(x[~test] if train else x[test])


def scan(picture, faster, rng):
    mask = lines(faster, rng)
    return to_k(picture.to(torch.complex64)) * mask, mask


def trained(faster):
    net = Unrolled()
    net.load_state_dict({k: v.float() for k, v in torch.load(DATA / "out" / f"unrolled_{faster}.pt", weights_only=True).items()})
    return net.eval()


def psnr(true, picture):
    return (10 * torch.log10(1 / ((picture.clamp(0, 1) - true.clamp(0, 1)) ** 2).mean((-2, -1)))).mean().item()


def spot(picture, y, x, size=2.2, bright=.5):
    """We paint a small bright spot into the picture, like a small lesion."""
    r = (torch.arange(SIZE)[:, None] - y) ** 2 + (torch.arange(SIZE)[None] - x) ** 2
    return picture + bright * torch.exp(-r / (2 * size ** 2))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "toy"
    rng = np.random.default_rng(0)
    if what == "train":
        faster, steps = int(sys.argv[2]), int(sys.argv[3])
        x = people(True)
        torch.manual_seed(0)
        net = Unrolled()
        print(f"{len(x)} slices, {sum(p.numel() for p in net.parameters()):,} numbers to learn")
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.05)
        begin, log = time.time(), []
        for step in range(1, steps + 1):
            true = x[rng.integers(0, len(x), 4)]
            if rng.random() < .5:
                true = true.flip(-1)
            measured, mask = scan(true, faster, rng)
            with torch.autocast("cpu", dtype=torch.bfloat16):         # shorter numbers, faster on new processors
                out = net(measured, mask)
            mistake = (out - true).abs().mean()
            opt.zero_grad(), mistake.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step(), plan.step()
            log.append(mistake.item())
            if step % 100 == 0:
                print(f"step {step:5d} {time.time() - begin:5.0f} s   mistake {np.mean(log[-100:]):.5f}", flush=True)
        torch.save({k: v.half() for k, v in net.state_dict().items()}, DATA / "out" / f"unrolled_{faster}.pt")
    elif what == "test":
        x = people(False)
        for faster in (4, 8):
            net, a, b = trained(faster), [], []
            with torch.no_grad():
                for i in range(0, len(x), 8):
                    measured, mask = scan(x[i:i + 8], faster, rng)
                    a.append(psnr(x[i:i + 8], to_picture(measured).abs())), b.append(psnr(x[i:i + 8], net(measured, mask)))
            print(f"{faster} times faster: without a network {np.mean(a):.1f} dB, the unrolled network {np.mean(b):.1f} dB")
    elif what == "spot":
        x = people(False)
        for faster in (4, 8):
            net, seen = trained(faster), []
            with torch.no_grad():
                for i in range(10, len(x), 5):
                    with_spot = spot(x[i], 96, 70)
                    measured, mask = scan(torch.stack([x[i], with_spot]), faster, rng)
                    y = net(measured, mask)
                    seen.append(((y[1] - y[0])[90:103, 64:77].max() / .5).item())
            print(f"{faster} times faster: this much of the spot is left: {np.mean(seen):.0%} in the mean, {np.min(seen):.0%} in the worst case")
    else:
        x = people(False)[20]
        k = to_k(x.to(torch.complex64))
        print(f"the picture {tuple(x.shape)}, the k-space {tuple(k.shape)}, and back: the largest mistake is {(to_picture(k).abs() - x).abs().max():.6f}")
        for faster in (4, 8):
            measured, mask = scan(x, faster, rng)
            print(f"{faster} times faster: {int(mask.sum())} of {SIZE} lines, without a network {psnr(x, to_picture(measured).abs()):.1f} dB")
        print("one place in k-space: the network says 7, the scanner has measured 5. After the step:", put_back(torch.tensor([7.]), torch.tensor([5.]), torch.tensor([True])).item())
