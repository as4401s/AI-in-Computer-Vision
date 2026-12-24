"""ORB, SIFT and the learned features of SuperPoint on the same two photos of a painted wall.

What it does : gives every method 1,000 keypoints per photo, pairs the points that choose each other, and counts how
               many pairs are right. For these two photos the true homography is known. Then it repeats the test with a
               dark, noisy copy of the second photo
What it needs: numpy, opencv-python, torch, and the free SuperPoint model (MIT licence). Get it once with
               git clone --depth 1 https://github.com/rpautrat/SuperPoint.git
What to expect: in daylight SuperPoint wins, in the dark copy ORB wins
Run          : python code/old_and_learned.py SuperPoint
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "SuperPoint")
sys.path.insert(0, str(folder))
from superpoint_pytorch import SuperPoint                                           # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
a = cv2.imread(str(DATA / "graf1.png"), cv2.IMREAD_GRAYSCALE)
b = cv2.imread(str(DATA / "graf3.png"), cv2.IMREAD_GRAYSCALE)
# the true way from photo a to photo b, measured by the makers of these pictures
H = np.array([[7.6285898e-01, -2.9922929e-01, 2.2567123e+02],
              [3.3443473e-01, 1.0143901e+00, -7.6999973e+01],
              [3.4663091e-04, -1.4364524e-05, 1.0]])

# --- 1. The learned model: how many numbers does it have? -----------------------------------------------------------------
net = SuperPoint(detection_threshold=0.0005, nms_radius=4).eval()
net.load_state_dict(torch.load(folder / "weights" / "superpoint_v6_from_tf.pth", map_location="cpu"))
print("SuperPoint parameters:", f"{sum(p.numel() for p in net.parameters()):,}")


def features(name, grey):
    """The 1,000 best keypoints of one picture, and their descriptors."""
    if name == "SuperPoint":
        with torch.no_grad():
            r = net({"image": torch.from_numpy(grey / 255.0).float()[None, None]})
        best = np.argsort(-r["keypoint_scores"][0].numpy())[:1000]
        return r["keypoints"][0].numpy()[best], r["descriptors"][0].numpy()[best]
    tool = cv2.ORB_create(1000, fastThreshold=5) if name == "ORB" else cv2.SIFT_create(1000, contrastThreshold=0.01)
    points, desc = tool.detectAndCompute(grey, None)
    return np.float32([p.pt for p in points]), desc


def compare(name, one, two):
    """Pair the points that choose each other, and count the pairs that are right within 4 pixels."""
    (pa, da), (pb, db) = features(name, one), features(name, two)
    norm = cv2.NORM_HAMMING if name == "ORB" else cv2.NORM_L2
    pairs = cv2.BFMatcher(norm, crossCheck=True).match(da, db)
    xa = np.float32([pa[m.queryIdx] for m in pairs])
    xb = np.float32([pb[m.trainIdx] for m in pairs])
    wrong = np.hypot(*(cv2.perspectiveTransform(xa[None], H)[0] - xb).T)
    return len(pairs), int((wrong < 4).sum())


# --- 2. A dark copy: only 15 % of the light, noise, and then stretched to full brightness again -------------------------------
rng = np.random.default_rng(0)
dark = np.clip(b * 0.15 + rng.normal(0, 5, b.shape), 0, 255).round()
low, high = np.percentile(dark, (1, 99))
dark = np.clip((dark - low) / (high - low) * 255, 0, 255).astype(np.uint8)
cv2.imwrite(str(DATA / "wall_dark.png"), dark)

for title, photo in (("daylight", b), ("dark and noisy", dark)):
    for name in ("ORB", "SIFT", "SuperPoint"):
        n, right = compare(name, a, photo)
        print(f"{title:15s} {name:10s} pairs {n}, right {right}")
