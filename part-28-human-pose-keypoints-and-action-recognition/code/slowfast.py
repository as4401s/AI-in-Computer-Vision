"""SlowFast in about 70 lines of PyTorch: a slow pathway for the look, a fast pathway for the movement.

What it needs:   torch, numpy, opencv-python. The weights (276 MB, trained on Kinetics-400 by Meta) are fetched once.
                 The original code: PyTorchVideo (Apache 2.0). We write the layers again, with the same names, so that the weights fit
What to expect:  python slowfast.py prints the size of both pathways after every stage
The idea is from Feichtenhofer and others, SlowFast Networks for Video Recognition, ICCV 2019
"""
import json
import pathlib

import cv2
import numpy as np
import torch
from torch import nn

from clips import fetch

MODELS = pathlib.Path(__file__).resolve().parent.parent / "data/models"
WEIGHTS = "https://dl.fbaipublicfiles.com/pytorchvideo/model_zoo/kinetics/SLOWFAST_4x16_R50.pyth"
CLASSES = "https://dl.fbaipublicfiles.com/pyslowfast/dataset/class_names/kinetics_classnames.json"


class Conv(nn.Module):
    """3D convolution and batch norm. `time` = how many pictures the filter sees at once."""
    def __init__(self, i, o, time, size, stride=1, names=("conv", "norm")):
        super().__init__()
        self.names = names
        setattr(self, names[0], nn.Conv3d(i, o, (time, size, size), (1, stride, stride), (time // 2, size // 2, size // 2), bias=False))
        setattr(self, names[1], nn.BatchNorm3d(o))

    def forward(self, x):
        return getattr(self, self.names[1])(getattr(self, self.names[0])(x))


class Stem(Conv):
    def forward(self, x):
        return nn.functional.max_pool3d(super().forward(x).relu(), (1, 3, 3), (1, 2, 2), (0, 1, 1))


class Branch(nn.Module):
    def __init__(self, i, m, o, time, stride):
        super().__init__()
        for name, conv in (("a", Conv(i, m, time, 1)), ("b", Conv(m, m, 1, 3, stride)), ("c", Conv(m, o, 1, 1))):
            setattr(self, f"conv_{name}", conv.conv)
            setattr(self, f"norm_{name}", conv.norm)

    def forward(self, x):
        x = self.norm_a(self.conv_a(x)).relu()                                  # 1 x 1, but over time
        x = self.norm_b(self.conv_b(x)).relu()                                  # 3 x 3 inside every picture
        return self.norm_c(self.conv_c(x))


class Block(nn.Module):
    def __init__(self, i, m, o, time, stride):
        super().__init__()
        self.branch2 = Branch(i, m, o, time, stride)
        if i != o:
            self.branch1_conv = nn.Conv3d(i, o, 1, (1, stride, stride), bias=False)
            self.branch1_norm = nn.BatchNorm3d(o)

    def forward(self, x):
        short = self.branch1_norm(self.branch1_conv(x)) if hasattr(self, "branch1_conv") else x
        return (short + self.branch2(x)).relu()


class Stage(nn.Module):
    def __init__(self, n, i, m, o, time, stride):
        super().__init__()
        self.res_blocks = nn.ModuleList([Block(i if k == 0 else o, m, o, time, stride if k == 0 else 1) for k in range(n)])

    def forward(self, x):
        for block in self.res_blocks:
            x = block(x)
        return x


class FastToSlow(nn.Module):
    """The fast pathway tells the slow one what it has seen: every 8th step, with twice as many channels."""
    def __init__(self, c):
        super().__init__()
        self.conv_fast_to_slow = nn.Conv3d(c, 2 * c, (5, 1, 1), (8, 1, 1), (2, 0, 0), bias=False)
        self.norm = nn.BatchNorm3d(2 * c)

    def forward(self, slow, fast):
        return torch.cat([slow, self.norm(self.conv_fast_to_slow(fast)).relu()], 1), fast


class Pair(nn.Module):
    def __init__(self, slow, fast, fusion=None):
        super().__init__()
        self.multipathway_blocks = nn.ModuleList([slow, fast])
        self.multipathway_fusion = FastToSlow(fusion) if fusion else None

    def forward(self, slow, fast):
        slow, fast = self.multipathway_blocks[0](slow), self.multipathway_blocks[1](fast)
        return self.multipathway_fusion(slow, fast) if self.multipathway_fusion else (slow, fast)


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2048 + 256, 400)                                  # 400 actions

    def forward(self, slow, fast):
        return self.proj(torch.cat([slow.mean((2, 3, 4)), fast.mean((2, 3, 4))], 1))


class SlowFast(nn.Module):
    def __init__(self):
        super().__init__()
        S = [Pair(Stem(3, 64, 1, 7, 2), Stem(3, 8, 5, 7, 2), 8)]
        i, f = 64 + 16, 8
        for n, m, stride, time, more in ((3, 64, 1, 1, 1), (4, 128, 2, 1, 1), (6, 256, 2, 3, 1), (3, 512, 2, 3, 0)):
            S.append(Pair(Stage(n, i, m, 4 * m, time, stride), Stage(n, f, m // 8, m // 2, 3, stride), m // 2 if more else None))
            i, f = 4 * m + m, m // 2
        self.blocks = nn.ModuleList(S + [nn.Identity(), Head()])

    def forward(self, slow, fast, tell=False):
        for block in self.blocks[:5]:
            slow, fast = block(slow, fast)
            if tell:
                print(f"   slow {tuple(slow.shape[1:])}   fast {tuple(fast.shape[1:])}")
        return self.blocks[6](slow, fast)


def load():
    """The network with its weights, and the names of the 400 actions."""
    net = SlowFast()
    file = fetch(WEIGHTS, MODELS / "SLOWFAST_4x16_R50.pyth")
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["model_state"])
    names = json.loads(fetch(CLASSES, MODELS / "kinetics_classnames.json").read_text())
    names = {number: name.strip('"') for name, number in names.items()}
    return net.eval(), [names[i] for i in range(400)]


def prepare(pictures, size=224):
    """32 pictures (blue, green, red) of about 2 seconds -> one tensor for each pathway."""
    out = []
    for p in pictures:
        h, w = p.shape[:2]
        k = size / min(h, w)
        p = cv2.resize(p, (max(size, round(w * k)), max(size, round(h * k))), interpolation=cv2.INTER_AREA)
        h, w = p.shape[:2]
        out.append(p[(h - size) // 2:(h - size) // 2 + size, (w - size) // 2:(w - size) // 2 + size, ::-1])
    fast = (torch.from_numpy(np.stack(out).astype(np.float32) / 255).permute(3, 0, 1, 2)[None] - .45) / .225
    slow = fast[:, :, torch.linspace(0, len(pictures) - 1, 4).long()]           # slow: 4 pictures, fast: 32 pictures
    return slow, fast


if __name__ == "__main__":
    net, names = load()
    parts = {"slow": 0, "fast": 0, "from fast to slow and head": 0}
    for name, p in net.named_parameters():
        parts["slow" if "pathway_blocks.0" in name else "fast" if "pathway_blocks.1" in name else "from fast to slow and head"] += p.numel()
    print({k: f"{v / 1e6:.1f} M numbers" for k, v in parts.items()})
    with torch.inference_mode():
        net(torch.zeros(1, 3, 4, 224, 224), torch.zeros(1, 3, 32, 224, 224), tell=True)
