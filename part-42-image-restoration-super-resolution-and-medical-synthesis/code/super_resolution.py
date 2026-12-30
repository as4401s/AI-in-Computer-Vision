"""super_resolution.py : a photo becomes four times as large. Three answers, and three ways to measure them.

  bicubic        no network: a soft curve through the pixels
  Swin2SR        a transformer from the family of SwinIR. It was trained to make the mistake as small as possible
  Real-ESRGAN    was trained with a judge. It wants a picture that looks real

  python super_resolution.py            all test photos
  python super_resolution.py my.png     your own small photo

What it needs:   torch, transformers, safetensors, numpy, opencv-python, lpips. At the first start it loads 180 MB from Hugging Face.
What to expect:  about two minutes without a graphics card, and data/out/large_<name>.png

Swin2SR: Apache License 2.0. Real-ESRGAN: BSD 3-Clause License.
"""
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch import nn

from breaking import small
from metrics import psnr, ssim
from test_photos import NAMES, photo, save


class Dense(nn.Module):
    """Five convolutions. Each one sees the results of all convolutions before it."""
    def __init__(self, n=64, g=32):
        super().__init__()
        for i in range(1, 6):
            setattr(self, f"conv{i}", nn.Conv2d(n + (i - 1) * g, n if i == 5 else g, 3, 1, 1))

    def forward(self, x):
        seen = x
        for i in range(1, 5):
            seen = torch.cat([seen, F.leaky_relu(getattr(self, f"conv{i}")(seen), .2)], 1)
        return x + .2 * self.conv5(seen)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

    def forward(self, x):
        return x + .2 * self.rdb3(self.rdb2(self.rdb1(x)))


class Generator(nn.Module):
    """The generator of ESRGAN: 23 blocks on the small picture, and only at the end it becomes larger, two times by two."""
    def __init__(self):
        super().__init__()
        c = lambda a, b: nn.Conv2d(a, b, 3, 1, 1)
        self.conv_first, self.body, self.conv_body = c(3, 64), nn.Sequential(*[Block() for _ in range(23)]), c(64, 64)
        self.conv_up1, self.conv_up2, self.conv_hr, self.conv_last = c(64, 64), c(64, 64), c(64, 64), c(64, 3)

    def forward(self, x):
        x = self.conv_first(x)
        x = x + self.conv_body(self.body(x))
        for up in (self.conv_up1, self.conv_up2):
            x = F.leaky_relu(up(F.interpolate(x, scale_factor=2, mode="nearest")), .2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), .2))


def esrgan():
    net = Generator()
    net.load_state_dict(load_file(hf_hub_download("Comfy-Org/Real-ESRGAN", "RealESRGAN_x4plus.safetensors")))
    return net.eval()


def swin():
    from transformers import Swin2SRForImageSuperResolution
    net = Swin2SRForImageSuperResolution.from_pretrained("caidas/swin2SR-classical-sr-x4-64").eval()
    return lambda x: net(pixel_values=x).reconstruction


@torch.no_grad()
def enlarge(net, picture):
    """OpenCV has blue first, the networks want red first. The sides must be multiples of 8."""
    h, w = picture.shape[:2]
    x = torch.from_numpy(picture[..., ::-1].copy()).permute(2, 0, 1)[None]
    x = F.pad(x, (0, -w % 8, 0, -h % 8), mode="reflect")
    return net(x)[0, :, :4 * h, :4 * w].clamp(0, 1).permute(1, 2, 0).numpy()[..., ::-1]


if __name__ == "__main__":
    ways = {"bicubic": lambda x: cv2.resize(x, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC), "Swin2SR": lambda x, n=swin(): enlarge(n, x), "Real-ESRGAN": lambda x, n=esrgan(): enlarge(n, x)}
    if len(sys.argv) > 1:
        x = cv2.imread(sys.argv[1]).astype(np.float32) / 255
        save("large_mine.png", *[way(x) for way in ways.values()])
        sys.exit()
    import lpips
    look = lpips.LPIPS(net="squeeze", verbose=False)
    tensor = lambda x: torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].float() * 2 - 1
    table = {name: [] for name in ways}
    for name in NAMES:
        true = photo(name)
        true = true[:true.shape[0] // 32 * 32, :true.shape[1] // 32 * 32]
        out = {k: way(small(true, 4)) for k, way in ways.items()}
        save(f"large_{name}.png", *out.values(), true)
        for k, x in out.items():
            with torch.no_grad():
                table[k].append((psnr(true, x), ssim(true, x), look(tensor(x), tensor(true)).item()))
            print(f"{name:9s} {k:12s} PSNR {table[k][-1][0]:.1f} dB   SSIM {table[k][-1][1]:.2f}   LPIPS {table[k][-1][2]:.2f}", flush=True)
    print("the mean of all photos (PSNR and SSIM: more is better, LPIPS: less is better)")
    for k, t in table.items():
        a, b, c = np.mean(t, 0)
        print(f"{k:12s} PSNR {a:.1f} dB   SSIM {b:.2f}   LPIPS {c:.2f}")
