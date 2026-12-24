"""The formulas of Video 3 in code: every line that you see on the screen, with its output.

What it does : turns a colour into a brightness, squeezes one real block of the cat like JPEG does,
               opens a grey window on a real scan, finds the place of a voxel, normalises a photo,
               and feeds a network with a data loader
What it needs: NumPy, Pillow, SciPy, pydicom, nibabel, PyTorch and torchvision
               (pip install numpy pillow scipy pydicom nibabel torch torchvision)
What to expect: the printed numbers are the numbers on the screen in the video
Run          : python code/formulas_in_code.py
"""
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom
import torch
from PIL import Image
from pydicom.data import get_testdata_file
from scipy.fft import dctn, idctn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

DATA = Path(__file__).resolve().parent.parent / "data"
np.set_printoptions(suppress=True, linewidth=120)


def title(text):
    """Print a heading, so the output is easy to follow."""
    print(f"\n{text}\n" + "-" * len(text))


# ---------------------------------------------------------------- 1. brightness
title("1. Brightness:  Y = 0.299 R + 0.587 G + 0.114 B")
for name, colour in (("orange box, in the light ", (200, 100, 50)), ("orange box, in the shadow", (100, 50, 25)),
                     ("pure green", (0, 255, 0)), ("pure blue", (0, 0, 255))):
    print(f"{name}: Y = {np.dot((0.299, 0.587, 0.114), colour):.1f}")

# ---------------------------------------------------------------- 2. one block of a JPEG
title("2. One block of the cat, squeezed like JPEG does it")
TABLE = np.array([[16, 11, 10, 16, 24, 40, 51, 61], [12, 12, 14, 19, 26, 58, 60, 55],
                  [14, 13, 16, 24, 40, 57, 69, 56], [14, 17, 22, 29, 51, 87, 80, 62],
                  [18, 22, 37, 56, 68, 109, 103, 77], [24, 35, 55, 64, 81, 104, 113, 92],
                  [49, 64, 78, 87, 103, 121, 120, 101], [72, 92, 95, 98, 112, 100, 103, 99]])

cat = Image.open(DATA / "cat.png").convert("L")
block = np.asarray(cat)[104:112, 128:136]
amounts = dctn(block - 128.0, norm="ortho")                    # how much of each pattern?
small = np.round(amounts / TABLE)                              # divide by the table, and round
back = idctn(small * TABLE, norm="ortho") + 128                # multiply again, and build the block

print("first amounts :", amounts[0, :4].round(1))
print("table         :", TABLE[0, :4])
print("rounded       :", small[0, :4].astype(int))
print("not zero      :", np.count_nonzero(small), "of 64")
print("largest error :", np.abs(back.round() - block).max().astype(int))

# ---------------------------------------------------------------- 3. window
title("3. Hounsfield units and the grey window")
scan = pydicom.dcmread(get_testdata_file("CT_small.dcm"))
stored = scan.pixel_array
hu = stored * scan.RescaleSlope + scan.RescaleIntercept        # HU = slope x stored + intercept

level, width = 40, 80
low = level - width / 2                                        # 0
grey = (np.clip((hu - low) / width, 0, 1) * 255).round()      # below: black, above: white
print("stored:", stored.min(), "to", stored.max())
print("HU    :", int(hu.min()), "to", int(hu.max()))
print("grey  :", int(grey.min()), "to", int(grey.max()))
for value in (-1000, 20, 40, 300):
    print(f"HU {value:5d} -> grey {np.clip((value - low) / width, 0, 1) * 255:.0f}")

# ---------------------------------------------------------------- 4. the affine
title("4. The affine: from the address of a voxel to millimetres")
scan = nib.load(DATA / "head_thick.nii.gz")
A = scan.affine
print(A.round(1))
print((A @ [50, 50, 10, 1]).round(1))                          # address -> millimetres
print((np.linalg.inv(A) @ [21, -13.5, -24.7, 1]).round())      # millimetres -> address

# ---------------------------------------------------------------- 5. normalise
title("5. Normalise:  z = (x / 255 - mean) / spread")
prepare = v2.Compose([
    v2.Resize(256), v2.CenterCrop(224),
    v2.PILToTensor(),
    v2.ToDtype(torch.float32, scale=True),                     # divide by 255
    v2.Normalize([0.485, 0.456, 0.406],                        # the averages
                 [0.229, 0.224, 0.225]),                       # the usual spreads
])
x = prepare(Image.open(DATA / "cat.png").convert("RGB"))
print(x.shape, x.dtype)
print(f"smallest {x.min():.2f}, largest {x.max():.2f}")
print(f"one red value of 200 becomes {(200 / 255 - 0.485) / 0.229:.2f}")

# ---------------------------------------------------------------- 6. the data loader
title("6. A data set and a data loader")


class Photos(Dataset):
    """A list of photos. The loader asks for one photo after the other."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        photo = Image.open(self.paths[i])
        return prepare(photo.convert("RGB"))


if __name__ == "__main__":                                     # the helpers start this file again; this line keeps them calm
    photos = Photos([DATA / "cat.png"] * 100)                  # one hundred times the same cat is enough to see the shapes
    loader = DataLoader(photos, batch_size=16, shuffle=True, num_workers=2)
    for batch in loader:
        print(batch.shape)
        break
    print(len(loader), "batches")
