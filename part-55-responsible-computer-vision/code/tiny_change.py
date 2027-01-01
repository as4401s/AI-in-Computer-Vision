"""
A tiny change, and the network sees something else: adversarial examples   (Video 55)

What it does:  takes ResNet-18, which knows 1,000 words, and real photos. For every pixel, we ask: in which direction does the mistake
               get bigger? Then we move every pixel by one tiny step in this direction (FGSM, Goodfellow and others, 2015).
               And we compare it with a random change that is just as big.
What it needs: torch, torchvision, pillow, numpy, and the folder imagenette2-320 (fast.ai, Apache 2.0).
Run:           python tiny_change.py FOLDER
What you see:  how many photos are still right after steps of 1, 2, 4 and 8 (of 255 grey levels).
               Use this only to test your own networks.
"""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

CLASSES = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
           "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}        # their places among the 1,000 words
MEAN, STD = torch.tensor([.485, .456, .406]).view(3, 1, 1), torch.tensor([.229, .224, .225]).view(3, 1, 1)
WORDS = torchvision.models.ResNet18_Weights.IMAGENET1K_V1.meta["categories"]


def picture(name):
    """A photo as numbers between 0 and 1: 3 x 224 x 224."""
    p = Image.open(name).convert("RGB")
    k = 256 / min(p.size)
    p = p.resize((round(p.width * k), round(p.height * k)), Image.BILINEAR)
    x, y = (p.width - 224) // 2, (p.height - 224) // 2
    return torch.from_numpy(np.asarray(p.crop((x, y, x + 224, y + 224)), np.float32) / 255).permute(2, 0, 1)


def network():
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval().requires_grad_(False)
    return lambda x: net((x - MEAN) / STD)


def tiny_change(net, x, right, step):
    """One step for every pixel, in the direction that makes the mistake bigger. Not more than 'step' of 255 grey levels."""
    x = x.clone().requires_grad_(True)
    mistake = F.cross_entropy(net(x), right)
    direction = torch.autograd.grad(mistake, x)[0].sign()       # only plus or minus one
    return (x + step / 255 * direction).clamp(0, 1).detach()


def main(folder):
    net = network()
    names = sorted(glob.glob(folder + "/val/*/*.JPEG"))[::int(os.environ.get("EVERY", 8))]
    right = {"no change": 0}
    for a in range(0, len(names), 32):
        x = torch.stack([picture(n) for n in names[a:a + 32]])
        y = torch.tensor([CLASSES[n.split(os.sep)[-2]] for n in names[a:a + 32]])
        count = lambda what, z: right.__setitem__(what, right.get(what, 0) + int((net(z).argmax(1) == y).sum()))
        count("no change", x)
        for step in (1, 2, 4, 8):
            count(f"{step} of 255, in the worst direction", tiny_change(net, x, y, step))
            noise = torch.randint(0, 2, x.shape, generator=torch.Generator().manual_seed(a)) * 2. - 1
            count(f"{step} of 255, random", (x + step / 255 * noise).clamp(0, 1))
    print(len(names), "photos")
    for what, n in right.items():
        print(f"{what:36s}{n / len(names):6.1%} right")


if __name__ == "__main__":
    main(sys.argv[1])
