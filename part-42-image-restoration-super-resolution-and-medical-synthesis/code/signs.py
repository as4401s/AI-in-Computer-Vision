"""signs.py : a network that sharpens blurry traffic signs. It has only seen 30, 50, 60 and 100. What does it do with an 80?

  python signs.py train 1500      trains the network, about 10 minutes without a graphics card
  python signs.py test            saves data/out/signs.png and counts which number we can read after the sharpening

We draw the signs ourselves, make them very small (10 x 10 pixels), and the network has to bring back 64 x 64 pixels.

What it needs:   torch, numpy, pillow
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

DATA = Path(__file__).resolve().parents[1] / "data"
SEEN, SIZE, TINY = ("30", "50", "60", "100"), 64, 10
FONT = str(DATA / "DejaVuSans-Bold.ttf")


def sign(number, rng=None):
    """A round sign: white, with a red ring and black numbers. With rng, it is a little turned, moved, larger or darker."""
    big = 512
    im = Image.new("RGB", (big, big), (96, 116, 104))
    d = ImageDraw.Draw(im)
    d.ellipse((26, 26, big - 26, big - 26), fill=(196, 24, 32))
    d.ellipse((84, 84, big - 84, big - 84), fill=(244, 244, 240))
    font = ImageFont.truetype(FONT, 224 if len(number) == 2 else 156)
    d.text((big / 2, big / 2 - 4), number, font=font, fill=(16, 16, 18), anchor="mm")
    if rng is not None:
        im = im.rotate(rng.uniform(-6, 6), Image.BICUBIC, translate=tuple(rng.uniform(-22, 22, 2)), fillcolor=(96, 116, 104))
        k = int(rng.uniform(0, 40))
        im = im.crop((k, k, big - k, big - k))
    x = np.asarray(im.resize((SIZE, SIZE), Image.LANCZOS)).astype(np.float32) / 255
    return x if rng is None else (x * rng.uniform(.75, 1.05)).clip(0, 1)


def far_away(x, rng):
    """The sign is far away: only 10 x 10 pixels, with a little noise. Then we make it large again, without a network."""
    im = Image.fromarray((x * 255).astype(np.uint8)).resize((TINY, TINY), Image.BOX)
    y = np.asarray(im).astype(np.float32) + rng.normal(0, 5, (TINY, TINY, 3))
    return np.asarray(Image.fromarray(y.clip(0, 255).astype(np.uint8)).resize((SIZE, SIZE), Image.BICUBIC)).astype(np.float32) / 255


class Sharpen(nn.Module):
    def __init__(self, n=32):
        super().__init__()
        c = lambda a, b, s=1: nn.Sequential(nn.Conv2d(a, b, 3, s, 1), nn.GroupNorm(8, b), nn.SiLU())
        self.a, self.b, self.c = c(3, n), c(n, 2 * n, 2), c(2 * n, 4 * n, 2)
        self.d = nn.Sequential(c(4 * n, 4 * n, 2), c(4 * n, 4 * n), nn.Upsample(scale_factor=2), c(4 * n, 4 * n))
        self.e, self.f = nn.Sequential(nn.Upsample(scale_factor=2), c(4 * n, 2 * n)), nn.Sequential(nn.Upsample(scale_factor=2), c(2 * n, n))
        self.g = nn.Sequential(c(n, n), nn.Conv2d(n, 3, 3, 1, 1))

    def forward(self, x):
        a = self.a(x)
        b = self.b(a)
        c = self.c(b)
        return x + self.g(self.f(self.e(self.d(c) + c) + b) + a)


def batch(numbers, rng, count):
    x = [sign(numbers[rng.integers(len(numbers))], rng) for _ in range(count)]
    y = [far_away(a, rng) for a in x]
    return [torch.from_numpy(np.stack(z)).permute(0, 3, 1, 2) for z in (y, x)]


def trained():
    net = Sharpen()
    net.load_state_dict({k: v.float() for k, v in torch.load(DATA / "out" / "signs.pt", weights_only=True).items()})
    return net.eval()


def examples(count=250):
    """Many clean signs of every number, turned and moved. We need them to read a sign."""
    rng = np.random.default_rng(5)
    return {n: np.stack([gray(sign(n, rng)) for _ in range(count)]) for n in SEEN + ("80",)}


def gray(x):
    """Only the numbers in the middle, always with the same brightness and contrast."""
    x = x.mean(2)[14:50, 8:56]
    return (x - x.mean()) / x.std()


def read(picture, many):
    """Which number is this? We look for the clean sign that looks the most like it."""
    return max(many, key=lambda n: (many[n] * gray(picture)).mean((1, 2)).max())


if __name__ == "__main__":
    if sys.argv[1] == "train":
        steps, rng = int(sys.argv[2]), np.random.default_rng(0)
        torch.manual_seed(0)
        net, begin, log = Sharpen(), time.time(), []
        opt = torch.optim.Adam(net.parameters(), 2e-3)
        plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=.1)
        for step in range(1, steps + 1):
            small, true = batch(SEEN, rng, 24)
            mistake = (net(small) - true).abs().mean()
            opt.zero_grad(), mistake.backward(), opt.step(), plan.step()
            log.append(mistake.item())
            if step % 100 == 0:
                print(f"step {step:5d} {time.time() - begin:5.0f} s   mistake {np.mean(log[-100:]):.4f}", flush=True)
        torch.save({k: v.half() for k, v in net.state_dict().items()}, DATA / "out" / "signs.pt")
    else:
        net, rng, many, rows = trained(), np.random.default_rng(1), examples(), []
        for number in SEEN + ("80",):
            true = np.stack([sign(number, rng) for _ in range(100)])
            small = np.stack([far_away(x, rng) for x in true])
            with torch.no_grad():
                sharp = net(torch.from_numpy(small).permute(0, 3, 1, 2)).clamp(0, 1).permute(0, 2, 3, 1).numpy()
            seen = [read(x, many) for x in sharp]
            print(f"the true sign: {number:3s}   after the sharpening we read: " + ", ".join(f"{n} ({seen.count(n)} of 100)" for n in sorted(set(seen), key=seen.count, reverse=True)))
            rows.append(np.concatenate([np.concatenate(list(z[:6]), 1) for z in (true, small, sharp)], 0))
        Image.fromarray((np.concatenate(rows) * 255).astype(np.uint8)).save(DATA / "out" / "signs.png")
