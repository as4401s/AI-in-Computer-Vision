"""From a video to a tensor, and a filter that looks into time.

What it does : takes sixteen frames with a stride of four, turns them into one tensor, runs the filter
               "after minus before" over time, and looks at the first layer of a real video network
What it needs: numpy, opencv-python, torch and torchvision
What to expect: the shape [16, 3, 112, 112]; large numbers only where the dog moves; and a first layer
               with 28,224 parameters
Run          : python code/clip_tensor.py
"""
from pathlib import Path

import cv2
import torch
import torch.nn.functional as F
from torchvision.models.video import r3d_18

HERE = Path(__file__).resolve().parent
name = str(HERE.parent / "data" / "dog.mp4")

# --- 1. Which frames do we want? Sixteen of them, always four apart ---------------------------------
wanted = range(0, 64, 4)
video = cv2.VideoCapture(name)
clip = []
for i in range(64):
    ok, frame = video.read()
    if i in wanted:
        frame = cv2.resize(frame, (112, 112))                 # small enough for the network
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)        # OpenCV gives blue, green, red
        clip.append(torch.from_numpy(frame))

# --- 2. One block of numbers: time, channels, height, width -------------------------------------------
x = torch.stack(clip).permute(0, 3, 1, 2) / 255
print("shape   :", list(x.shape))
print("numbers :", f"{x.numel():,}")
print("range   :", round(float(x.min()), 2), "to", round(float(x.max()), 2))
fps = video.get(cv2.CAP_PROP_FPS)
print("covers  :", round(16 * 4 / fps, 2), "seconds")

# --- 3. A filter that looks into time: after minus before ------------------------------------------------
grey = x.mean(1)                                              # [16, 112, 112]
k = torch.tensor([-1.0, 0.0, 1.0]).view(1, 1, 3, 1, 1)        # three moments, one pixel
change = F.conv3d(grey[None, None], k)[0, 0].abs()            # [14, 112, 112]
print("changed :", f"{100 * float((change > 0.1).float().mean()):.1f} % of the pixels")

# --- 4. The first layer of a real video network ------------------------------------------------------------
network = r3d_18(weights=None).eval()                         # the shapes are the same without weights
first = network.stem[0]
print("filters :", list(first.weight.shape))
print("layer   :", f"{first.weight.numel():,} parameters")
print("network :", f"{sum(p.numel() for p in network.parameters()):,} parameters")
with torch.no_grad():
    out = first(x.permute(1, 0, 2, 3)[None])                  # the network wants channels before time
print("out     :", list(out.shape[1:]))
