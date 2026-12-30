"""pose_net.py : two small networks after the idea of FoundationPose (Wen and others, 2024).

  Refiner   sees our guess and the photo, and says: move the guess by this much, and turn it by this much
  Judge     sees many guesses at once, and gives a score to every one of them

Both start with the same kind of encoder. It is used twice, with the same weights: for the drawing and for the photo.
FoundationPose works in the same way, but with crops of 160 x 160 pixels and much larger layers.

What it needs:   torch, numpy
What to expect:  the shape after every step, and how many numbers the networks learn
"""
import torch
from torch import nn


def conv(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True))


class Res(nn.Module):
    """Two convolutions, and a way around them."""

    def __init__(self, n):
        super().__init__()
        self.a, self.b = conv(n, n), nn.Sequential(nn.Conv2d(n, n, 3, 1, 1, bias=False), nn.BatchNorm2d(n))

    def forward(self, x):
        return torch.relu(x + self.b(self.a(x)))


class Compare(nn.Module):
    """The drawing and the photo go through the same encoder. Then they are put together: 64 patches with 128 numbers."""

    def __init__(self, n=128):
        super().__init__()
        self.encoder = nn.Sequential(conv(6, 32, 2), conv(32, 64, 2), Res(64))            # 64 x 64 -> 16 x 16
        self.together = nn.Sequential(conv(128, n), Res(n), conv(n, n, 2), Res(n))        # 16 x 16 -> 8 x 8
        self.place = nn.Parameter(torch.zeros(1, 64, n))

    def forward(self, drawing, photo):
        both = torch.cat([self.encoder(drawing), self.encoder(photo)], 1)
        return self.together(both).flatten(2).transpose(1, 2) + self.place


def attention(n):
    return nn.TransformerEncoderLayer(n, 4, 2 * n, dropout=0., activation="gelu", batch_first=True, norm_first=True)


class Refiner(nn.Module):
    """What must change? Three numbers for the place, and three numbers for the rotation (axis times angle)."""

    def __init__(self, n=128):
        super().__init__()
        self.compare = Compare(n)
        self.move, self.turn = attention(n), attention(n)
        self.dt, self.dr = nn.Linear(n, 3), nn.Linear(n, 3)

    def forward(self, drawing, photo):
        x = self.compare(drawing, photo)
        return self.dt(self.move(x).mean(1)), self.dr(self.turn(x).mean(1))


class Judge(nn.Module):
    """First every guess is compared with the photo. Then all guesses look at each other, and each one gets a score."""

    def __init__(self, n=128):
        super().__init__()
        self.compare, self.look, self.others = Compare(n), attention(n), attention(n)
        self.score = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, 1))

    def features(self, drawing, photo):
        return self.look(self.compare(drawing, photo)).mean(1)             # one list of 128 numbers per guess

    def forward(self, f):
        return self.score(self.others(f))[..., 0]                          # f: photos x guesses x 128


def count(net):
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    drawing, photo = torch.randn(2, 5, 6, 64, 64)
    r, j = Refiner().eval(), Judge().eval()
    print("drawing and photo   ", tuple(drawing.shape), "= 5 guesses, 3 colours + 3 places, 64 x 64 pixels")
    print("after the encoder   ", tuple(r.compare.encoder(drawing).shape), "the same weights for both")
    print("compared            ", tuple(r.compare(drawing, photo).shape), "= 64 patches with 128 numbers")
    dt, dr = r(drawing, photo)
    print("refiner             ", tuple(dt.shape), "how far to move,", tuple(dr.shape), "how to turn")
    f = j.features(drawing, photo)
    print("judge               ", tuple(f.shape), "->", tuple(j(f[None]).shape), "one score per guess")
    print(f"learned numbers: refiner {count(r):,}, judge {count(j):,}")
