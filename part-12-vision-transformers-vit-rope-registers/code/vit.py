"""A Vision Transformer from zero: patches, attention, blocks. Every step prints its shape, and at the end it knows our corgi.

What it does : 1. cuts a photo into patches, once by hand and once with a convolution, and compares the two
               2. builds attention, the block, and the whole network (size Base, patches of 16 x 16 pixels)
               3. counts all weights, loads trained weights, and asks for the name of the photo
What it needs: torch, timm, torchvision (only for the names), opencv-python. Downloads 346 MB in the first run
Run          : python code/vit.py
"""
import math
from pathlib import Path

import cv2
import torch
from torch import nn

DATA = Path(__file__).resolve().parent.parent / "data"


class Patches(nn.Module):
    """Cut the photo into squares, and turn every square into a list of numbers."""

    def __init__(self, size=16, width=768):
        super().__init__()
        self.proj = nn.Conv2d(3, width, kernel_size=size, stride=size)

    def forward(self, x):
        x = self.proj(x)                          # a small map: 14 x 14 places
        return x.flatten(2).transpose(1, 2)       # one long row of tokens


class Attention(nn.Module):
    """Every token asks a question, compares it with all name badges, and mixes the answers."""

    def __init__(self, width=768, heads=12):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        n, t, w = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(w // self.heads)
        shares = scores.softmax(dim=-1)
        x = (shares @ v).transpose(1, 2).reshape(n, t, w)
        return self.proj(x)


class Mlp(nn.Module):
    """Every token thinks alone: four times as wide, and back."""

    def __init__(self, width):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(width, 4 * width), nn.Linear(4 * width, width)

    def forward(self, x):
        return self.fc2(nn.functional.gelu(self.fc1(x)))


class Block(nn.Module):
    """Talk together, then think alone. Both times with a skip connection."""

    def __init__(self, width=768, heads=12):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(width, eps=1e-6), Attention(width, heads)
        self.norm2, self.mlp = nn.LayerNorm(width, eps=1e-6), Mlp(width)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ViT(nn.Module):
    """The whole network: patches, class token, positions, twelve blocks, and one last layer for 1,000 names."""

    def __init__(self, width=768, depth=12, heads=12, names=1000, places=196):
        super().__init__()
        self.patch_embed = Patches(16, width)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, width))
        self.pos_embed = nn.Parameter(torch.zeros(1, places + 1, width))
        self.blocks = nn.Sequential(*[Block(width, heads) for _ in range(depth)])
        self.norm, self.head = nn.LayerNorm(width, eps=1e-6), nn.Linear(width, names)

    def forward(self, x, show=False, order=None, positions=True):
        def say(text, x):
            if show:
                print(f"  {text:28s} {tuple(x.shape)}")
        say("photo", x)
        x = self.patch_embed(x)
        say("patches", x)
        if order is not None:                     # the puzzle test: mix the patches
            x = x[:, order]
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x], dim=1)
        say("with the class token", x)
        if positions:
            x = x + self.pos_embed
        x = self.blocks(x)
        say("after twelve blocks", x)
        x = self.head(self.norm(x)[:, 0])
        say("scores, class token only", x)
        return x


def photo(file=DATA / "corgi.jpg", size=224):
    """Red first, colour first, and numbers from -1 to 1, as this network has learned them."""
    a = cv2.resize(cv2.imread(str(file)), (size, size), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    return (torch.from_numpy(a).permute(2, 0, 1).float() / 255 - 0.5)[None] / 0.5


def trained():
    """Our own network with trained weights (ViT-B/16, Apache 2.0)."""
    import timm
    model = ViT().eval()
    model.load_state_dict(timm.create_model("vit_base_patch16_224.augreg2_in21k_ft_in1k", pretrained=True).state_dict())
    return model


if __name__ == "__main__":
    from torchvision.models import ViT_B_16_Weights
    x = photo()

    # 1. Patches by hand, and with a convolution
    cut = Patches()
    flat = x.unfold(2, 16, 16).unfold(3, 16, 16).permute(0, 2, 3, 1, 4, 5).reshape(1, 196, 768)     # 16 * 16 * 3 numbers
    by_hand = flat @ cut.proj.weight.flatten(1).T + cut.proj.bias
    print("one patch is a list of", flat.shape[2], "numbers;  patches:", tuple(cut(x).shape))
    print(f"largest difference between by hand and convolution: {(by_hand - cut(x)).abs().max():.6f}")

    # 2. The whole network, and its weights
    model = ViT()
    def count(m):
        return sum(p.numel() for p in m.parameters())
    for name, part in (("patches", model.patch_embed), ("one block", model.blocks[0]), ("twelve blocks", model.blocks), ("last layer", model.head), ("all together", model)):
        print(f"  {name:14s} {count(part):>10,} weights")

    # 3. Trained weights
    model = trained()
    with torch.no_grad():
        p = model(x, show=True).softmax(dim=-1)[0]
    names = ViT_B_16_Weights.IMAGENET1K_V1.meta["categories"]
    for i in p.argsort(descending=True)[:3].tolist():
        print(f"  {names[i]:22s} {100 * p[i]:.1f} %")
