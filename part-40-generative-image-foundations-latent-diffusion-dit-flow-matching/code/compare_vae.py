"""compare_vae.py : what do the losses do? The same butterflies, real, from the network that learned only with pixels, and with all losses.

What it needs:   torch, pillow, data/pictures.tar.gz, data/out/vae_pixels.pt and data/out/vae_full.pt
What to expect:  some seconds; data/out/compare_vae.jpg (row 1: real, row 2: only pixels, row 3: all losses)
"""
import torch
import torch.nn.functional as F

from pictures import DATA, load, sheet, to_net
from vae import VAE


def fine(x):
    """How much do neighbouring pixels change? Fine lines give a large number, blur gives a small one."""
    return (x[..., 1:] - x[..., :-1]).abs().mean().item() * 127.5


if __name__ == "__main__":
    x = to_net(load()[0][torch.arange(5, 963, 97)])                  # ten butterflies
    rows = [x]
    print(f"{'real':12s} fine lines {fine(x):.2f}")
    for name in ("pixels", "full"):
        net = VAE().eval()
        net.load_state_dict({k: v.float() for k, v in torch.load(DATA / "out" / f"vae_{name}.pt", weights_only=True).items()})
        with torch.no_grad():
            y = net.decoder(net.encode(x)[0])
        print(f"{name:12s} fine lines {fine(y):.2f}   mistake of the pixels {(y - x).abs().mean() * 127.5:.2f} of 255")
        rows.append(y)
    sheet(torch.cat(rows), len(x), "compare_vae.jpg")
    print("saved: data/out/compare_vae.jpg")
