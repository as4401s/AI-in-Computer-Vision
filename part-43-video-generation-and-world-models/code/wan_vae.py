"""wan_vae.py : makes a film small with the 3D causal VAE of Wan 2.1, and large again.

  python wan_vae.py my_film.mp4        the first 17 frames, 256 x 448 pixels

It prints the shapes and the PSNR. Then it hides the last four frames, to see which parts of the latent change.
What it needs:   torch, diffusers, numpy, opencv-python. It downloads the network one time (508 MB, Apache 2.0). About three minutes
"""
import sys

import cv2
import numpy as np
import torch
from diffusers import AutoencoderKLWan


def read(path, frames=17, height=256, width=448):
    film = cv2.VideoCapture(path)
    out = []
    for _ in range(frames):
        ok, f = film.read()
        if not ok:
            sys.exit(f"the film needs at least {frames} frames")
        out.append(cv2.cvtColor(cv2.resize(f, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
    return torch.from_numpy(np.stack(out)).permute(3, 0, 1, 2)[None].float() / 127.5 - 1      # 1 x 3 colours x time x height x width


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", subfolder="vae").eval()
    print(f"the network: {sum(p.numel() for p in vae.parameters()) / 1e6:.0f} million learned numbers")
    x = read(sys.argv[1])
    z = vae.encode(x).latent_dist.mode()
    y = vae.decode(z).sample.clamp(-1, 1)
    print("the film  ", tuple(x.shape), f"{x.numel():,} numbers")
    print("the latent", tuple(z.shape), f"{z.numel():,} numbers, {x.numel() / z.numel():.0f} times fewer")
    print(f"PSNR of the film that comes out again: {-10 * torch.log10(((x - y) / 2).pow(2).mean()):.1f} dB")
    hidden = x.clone()
    hidden[:, :, 13:] = -1                                       # frames 14 to 17 become black
    change = (vae.encode(hidden).latent_dist.mode() - z).abs().mean((0, 1, 3, 4))
    print("the last four frames are black. The five parts of the latent change by", [round(c, 4) for c in change.tolist()])
