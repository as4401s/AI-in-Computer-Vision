"""Four mistakes that give no error message, and what a network makes of them.

What it does : shows a real network (ResNet-18) the same cat, first correctly, then with red and blue
               swapped, and then without normalising; forgets the intercept of a real scan;
               and swaps left and right
What it needs: NumPy, Pillow, pydicom, PyTorch and torchvision
               (pip install numpy pillow pydicom torch torchvision)
               the first run downloads the network (about 45 MB)
What to expect: cat 97 %, then 89 %, then a fly; water at 1024 instead of 0; and two flipped pictures
               that look normal
Run          : python code/four_mistakes.py
"""
from pathlib import Path

import numpy as np
import pydicom
import torch
from PIL import Image
from pydicom.data import get_testdata_file
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import functional as F

HERE = Path(__file__).resolve().parent
weights = ResNet18_Weights.IMAGENET1K_V1
network = resnet18(weights=weights).eval()
names = weights.meta["categories"]


def make_tensor(photo, normalise=True):
    """The five stations for a photo: decode, same size, same range, right order."""
    photo = F.center_crop(F.resize(photo, 256), 224)
    x = F.to_tensor(photo)                                    # [3, 224, 224], numbers from 0 to 1
    if not normalise:
        return x * 255                                        # the mistake: numbers from 0 to 255
    return F.normalize(x, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def report(text, x):
    """Show what you should always look at, and then the answer of the network."""
    with torch.no_grad():
        chance = network(x[None]).softmax(1)[0]
    best = int(chance.argmax())
    print(f"{text:22} smallest {x.min():6.2f}, largest {x.max():6.2f} -> {names[best]}, {chance[best]:.0%}")


cat = Image.open(HERE.parent / "data" / "cat.png").convert("RGB")
report("correct", make_tensor(cat))

# Mistake 1: another library gives us blue, green, red, and nobody swaps it back.
swapped = Image.fromarray(np.asarray(cat)[..., ::-1].copy())
report("1. red and blue", make_tensor(swapped))

# Mistake 2: somebody forgot to normalise. The photo looks perfect, the numbers are not.
report("2. not normalised", make_tensor(cat, normalise=False))

# Mistake 3: the intercept is missing, and water becomes bone.
scan = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
water = -float(scan.RescaleIntercept) / float(scan.RescaleSlope)
print(f"3. no intercept        water is stored as {water:.0f}; without the intercept it stays {water:.0f} instead of 0")

# Mistake 4: left and right are swapped. The numbers are the same, only the order is different.
image = scan.pixel_array
flipped = image[:, ::-1]
print(f"4. left and right      same smallest and largest number: {image.min() == flipped.min() and image.max() == flipped.max()},"
      f" same picture: {np.array_equal(image, flipped)}")

print("\nThe cure: before the model starts, print the shape, the smallest and the largest number, and draw the picture.")
