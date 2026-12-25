"""Five small networks learn from ImageNette: which building block is best, and who needs more photos?

What it does : 1. trains blocks of ResNet, MobileNet and ConvNeXt-V2, and a small Vision Transformer, with 9,469 photos.
                  All of them have about the same number of weights
               2. trains the ConvNeXt-V2 network and the transformer again with only one tenth of the photos
What it needs: numpy, torch, torchvision, pillow (ImageNette: 95 MB in the first run). About ninety minutes without a graphics card
Run          : python code/train_small.py            (or only some of them: python code/train_small.py resnet mobilenet)
"""
import sys

import torch

from blocks import count
from load_imagenette import DATA, load
from small_nets import SmallConvNet, SmallViT, right, tensor, train

NETWORKS = {
    "resnet": lambda: SmallConvNet("resnet", (44, 88, 176), (2, 2, 3)),
    "mobilenet": lambda: SmallConvNet("mobilenet", (28, 56, 112), (2, 2, 3)),
    "convnext": lambda: SmallConvNet("convnext", (28, 56, 112), (2, 2, 3)),
    "convnext_without_grn": lambda: SmallConvNet("convnext", (28, 56, 112), (2, 2, 3), grn=False),
    "vit": lambda: SmallViT(96, 4, 3),
}
PLAN = [("resnet", 1), ("mobilenet", 1), ("convnext_without_grn", 1), ("convnext", 1), ("vit", 1), ("convnext", 10), ("vit", 10)]

if __name__ == "__main__":
    torch.set_num_threads(1)                 # one thread gives the same numbers in every run
    x, y, x_test, y_test = load(96)
    x, y, x_test, y_test = tensor(x), torch.from_numpy(y).long(), tensor(x_test), torch.from_numpy(y_test).long()
    for name, part in PLAN:
        label = name if part == 1 else f"{name}/{part}"
        if len(sys.argv) > 1 and label not in sys.argv[1:]:
            continue
        torch.manual_seed(0)
        model = NETWORKS[name]()
        epochs = 12 if part == 1 else 60
        train(model, x[::part], y[::part], epochs)
        print(f"{name:21s} {count(model):>8,} weights   {len(x[::part]):>5,} photos   {epochs} epochs   "
              f"right for {right(model, x_test, y_test):.1f} % of {len(x_test):,} new photos", flush=True)
        torch.save(model.state_dict(), DATA / f"{label.replace('/', '_')}.pt")
