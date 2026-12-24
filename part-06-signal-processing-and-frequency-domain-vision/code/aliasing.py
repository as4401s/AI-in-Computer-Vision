"""Shows what goes wrong when a picture is made smaller without a blur, and how a real network suffers from it.

What it does: shrinks a photo of a cloth in three ways and measures the false patterns, then moves the photo of a
waterfall to the side, pixel by pixel, and asks ResNet-18 what it sees.
What it needs: numpy, opencv-python, torch, torchvision (the network is downloaded once, 45 MB).
Input: data/cloth.jpg, data/waterfall.png. What to expect: the numbers of the video.
"""
from pathlib import Path
import cv2
import torch
import torchvision

DATA = Path(__file__).resolve().parents[1] / "data"

# ---- three ways to make a picture six times smaller
cloth = cv2.imread(str(DATA / "cloth.jpg"), 0)
h, w = cloth.shape

every_6th = cloth[3::6, 3::6]
standard = cv2.resize(cloth, (w // 6, h // 6))
area = cv2.resize(cloth, (w // 6, h // 6), interpolation=cv2.INTER_AREA)

for small in (every_6th, standard, area):
    print(small.shape, small.std().round(1))

# ---- move a photo by one pixel at a time and ask a real network
weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
net = torchvision.models.resnet18(weights=weights).eval()
names = weights.meta["categories"]
mean, std = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]

photo = cv2.imread(str(DATA / "waterfall.png"))[..., ::-1]
wide = cv2.copyMakeBorder(photo.copy(), 0, 0, 40, 40, cv2.BORDER_REFLECT)      # a mirror at the sides, so that we have room to move
y, x0 = (wide.shape[0] - 224) // 2, (wide.shape[1] - 224) // 2 - 16
batch = torch.stack([(torch.from_numpy(wide[y:y + 224, x0 + s:x0 + s + 224].copy()).permute(2, 0, 1).float() / 255 - mean) / std for s in range(33)])
with torch.no_grad():
    p = net(batch).softmax(1)
bridge = names.index("suspension bridge")
answers = [names[k] for k in p.argmax(1)]
for s in range(5, 9):
    print(f"moved by {s} pixels: suspension bridge {100 * p[s, bridge]:.0f} %, answer: {answers[s]}")
print("the answer changes", sum(a != b for a, b in zip(answers, answers[1:])), "times in", len(answers) - 1, "steps")
