"""paint.py : the trained networks paint new pictures from nothing but noise.

What it needs:   torch, pillow, data/out/small.pt and data/out/blood.pt (from train_images.py)
What to expect:  pictures in data/out. DDPM with 1,000 steps takes some minutes, DDIM with 50 steps only some seconds

  python paint.py small          # every digit and every piece of clothing, DDIM, 50 steps
  python paint.py blood          # eight kinds of blood cells
  python paint.py compare        # DDPM with 1,000 steps against DDIM with 50 and 10 steps, with the time
  python paint.py guidance       # the digit 7 with a little and with a lot of guidance
"""
import sys
import time

import torch
from PIL import Image

from diffusion import ddim, ddpm
from pictures import DATA
from unet import UNet


def load(what):
    net = UNet(3, 32, 8) if what == "blood" else UNet(1, 32, 20)
    net.load_state_dict({k: v.float() for k, v in torch.load(DATA / "out" / f"{what}.pt", weights_only=True).items()})
    return net.eval()


def sheet(x, columns, name, zoom=3):
    """Many small pictures on one large sheet."""
    x = ((x.clamp(-1, 1) + 1) * 127.5).byte()
    rows = len(x) // columns
    x = x[:rows * columns].reshape(rows, columns, *x.shape[1:]).permute(0, 3, 1, 4, 2).reshape(rows * 28, columns * 28, -1).numpy()
    im = Image.fromarray(x[..., 0] if x.shape[2] == 1 else x)
    im.resize((im.width * zoom, im.height * zoom), Image.NEAREST).save(DATA / "out" / name)


if __name__ == "__main__":
    what = sys.argv[1]
    torch.manual_seed(0)
    if what in ("small", "blood"):
        net, kinds, n = load(what), 8 if what == "blood" else 20, 10
        x = ddim(net, (kinds * n, 3 if what == "blood" else 1, 28, 28), 50, torch.arange(kinds).repeat_interleave(n), 2.)
        sheet(x, n, f"{what}.png")
    if what == "compare":
        net, label = load("small"), torch.arange(20)
        for name, paint in (("ddpm1000", lambda: ddpm(net, (20, 1, 28, 28), label)), ("ddim50", lambda: ddim(net, (20, 1, 28, 28), 50, label)), ("ddim10", lambda: ddim(net, (20, 1, 28, 28), 10, label))):
            torch.manual_seed(1)
            start = time.time()
            sheet(paint(), 20, name + ".png")
            print(f"{name:9s} 20 pictures in {time.time() - start:6.1f} seconds", flush=True)
    if what == "guidance":
        net, x = load("small"), []
        for w in (0., 1., 3., 8.):
            torch.manual_seed(2)
            x.append(ddim(net, (12, 1, 28, 28), 50, torch.full((12,), 7), w))
        sheet(torch.cat(x), 12, "guidance.png")
