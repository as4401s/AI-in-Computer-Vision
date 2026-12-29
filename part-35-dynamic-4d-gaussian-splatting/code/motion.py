"""motion.py : two ways to move blobs. A deformation field with six flat sheets (4DGS), and a few shared motions
(Shape of Motion). Both are used by train_4d.py.

What it needs:   torch
What to expect:  python motion.py prints the sizes of both
"""
import torch
from torch import nn
from torch.nn.functional import grid_sample, normalize, softmax

PAIRS = [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]                 # xy, xz, yz, and xt, yt, zt


class DeformationField(nn.Module):
    """A place and a time go in. A shift, a turn and a change of the size come out."""

    def __init__(self, size=64, numbers=16):
        super().__init__()
        self.sheets = nn.ParameterList([nn.Parameter(1 + .1 * torch.randn(1, numbers, size, size)) for _ in PAIRS])
        self.small = nn.Sequential(nn.Linear(numbers, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.shift, self.turn, self.size = nn.Linear(64, 3), nn.Linear(64, 4), nn.Linear(64, 3)
        for head in (self.shift, self.turn, self.size):                  # at the start, nothing moves
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, places, time):
        spot = torch.cat([places, time.expand(len(places), 1)], 1)   # all from -1 to 1
        memory = 1
        for (a, b), sheet in zip(PAIRS, self.sheets):
            here = grid_sample(sheet, spot[None, None, :, [a, b]], align_corners=True)
            memory = memory * here[0, :, 0].T   # multiply all six
        x = self.small(memory)
        return self.shift(x), self.turn(x), self.size(x)


class SharedMotions(nn.Module):
    """A few motions for all blobs. Every blob has one weight per motion."""

    def __init__(self, blobs, motions=12, moments=40):
        super().__init__()
        still = torch.tensor([1., 0, 0, 0, 1, 0])                        # six numbers of a turn: do not turn
        self.turns = nn.Parameter(still.repeat(motions, moments, 1))
        self.steps = nn.Parameter(torch.zeros(motions, moments, 3))
        self.weights = nn.Parameter(.1 * torch.randn(blobs, motions))

    def forward(self, places, moment):
        w = softmax(self.weights, 1)                                     # the weights of a blob add up to 1
        a, b = (w @ self.turns[:, moment]).split(3, 1)                   # mix the turns, and make a real turn again
        a = normalize(a, dim=1)
        b = normalize(b - (a * b).sum(1, keepdim=True) * a, dim=1)
        R = torch.stack([a, b, torch.linalg.cross(a, b)], 2)
        return torch.einsum("nij,nj->ni", R, places) + w @ self.steps[:, moment], R


def quaternion(R):
    """A 3 x 3 table becomes a quaternion (w, x, y, z)."""
    w = (1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]).clamp(min=1e-6).sqrt() / 2
    return torch.stack([w, (R[:, 2, 1] - R[:, 1, 2]) / (4 * w), (R[:, 0, 2] - R[:, 2, 0]) / (4 * w), (R[:, 1, 0] - R[:, 0, 1]) / (4 * w)], 1)


def chain(a, b):
    """First turn b, then turn a."""
    w, x, y, z = a.unbind(1)
    W, X, Y, Z = b.unbind(1)
    return torch.stack([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y,
                        w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W], 1)


if __name__ == "__main__":
    count = lambda net: sum(p.numel() for p in net.parameters())
    print("six sheets and a small network: %d numbers" % count(DeformationField()))
    print("12 shared motions, 40 moments, 30,000 blobs: %d numbers" % count(SharedMotions(30000)))
