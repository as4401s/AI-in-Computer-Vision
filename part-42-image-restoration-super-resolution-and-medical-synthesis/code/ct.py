"""ct.py : a CT scan with a quarter of the dose. How much noise is left after our small network, and is a small vessel still there?

  data/ct_test.npz holds one person that the network has never seen: the scan with a quarter of the dose, and with the full dose.
  The grey values go from -160 to 240 Hounsfield units (HU): water is 0, fat about -100, the liver with contrast about 100.

What it needs:   numpy, opencv-python, torch, data/out/dncnn_ct.pt, data/ct_test.npz
"""
import cv2
import numpy as np

from dncnn import DATA, clean_up, trained
from metrics import psnr, ssim
from test_photos import save

if __name__ == "__main__":
    d, net = np.load(DATA / "ct_test.npz"), trained("ct")
    low, full = (d[k].astype(np.float32) / 255 for k in ("low", "full"))
    inside = np.stack([cv2.erode((f > .1).astype(np.uint8), np.ones((9, 9))) for f in full]) > 0
    ways = {"quarter dose": lambda x: x, "Gaussian blur": lambda x: cv2.GaussianBlur(x, (0, 0), 1.), "our DnCNN": lambda x: clean_up(net, x)}
    out = {}
    for name, way in ways.items():
        y = np.stack([way(x) for x in low])
        out[name] = y
        noise = 400 * np.sqrt(np.mean((y - full)[inside] ** 2))
        print(f"{name:14s} PSNR {np.mean([psnr(f, a) for f, a in zip(full, y)]):.1f} dB   SSIM {np.mean([ssim(f, a) for f, a in zip(full, y)]):.3f}   the difference to the full dose: {noise:.0f} HU")
    k = 24
    save("ct.png", out["quarter dose"][k], out["our DnCNN"][k], full[k])
