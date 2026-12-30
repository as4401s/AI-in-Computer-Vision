"""paint.py : a sentence becomes a picture. CLIP reads the sentence, the DiT walks from noise to a latent, and the decoder makes it large.

What it needs:   torch, pillow, data/text.npz, data/out/vae_full.pt and data/out/dit.pt
What to expect:  some seconds

  python paint.py "a blue and black butterfly"
  python paint.py "a blue and black butterfly" 25 5   # 25 steps, guidance 5
  python paint.py all                             # all colours and all blood cells
  python paint.py steps                           # 1, 2, 4, 8, 16 and 50 steps with the same noise
  python paint.py guidance                        # guidance 0, 1, 3 and 12, for "a blue and black butterfly"
"""
import sys
import time

import torch

from dit import DiT
from flow import paint
from pictures import DATA, KINDS, sheet
from text import COLOURS, vectors
from vae import VAE


def load():
    vae, dit = VAE().eval(), DiT().eval()
    vae.load_state_dict({k: v.float() for k, v in torch.load(DATA / "out" / "vae_full.pt", weights_only=True).items()})
    d = torch.load(DATA / "out" / "dit.pt", weights_only=True)
    size = d.pop("size")
    dit.load_state_dict({k: v.float() for k, v in d.items()})
    return vae, dit, size


@torch.no_grad()
def picture(vae, dit, size, sentences, steps=25, w=3., seed=0):
    torch.manual_seed(seed)
    z = paint(dit, (len(sentences), 4, 16, 16), vectors(sentences), steps, w)      # the thumbnail
    return vae.decoder(z * size)                                                   # and now large


if __name__ == "__main__":
    what, net = sys.argv[1], load()
    a = lambda c: ("an " if c[0] == "o" else "a ") + c + " butterfly"
    if what == "all":
        s = [a(c) for c in COLOURS for _ in range(8)] + [f"a blood cell, {k}" for k in KINDS for _ in range(8)]
        sheet(picture(*net, s), 16, "all.jpg")
    elif what == "steps":
        s = [a("blue and black")] + [a(c) for c in ("orange", "yellow", "black", "white", "brown")] + ["a blood cell, eosinophil", "a blood cell, monocyte"]
        for n in (1, 2, 4, 8, 16, 50):
            start = time.time()
            x = picture(*net, s, n)
            print(f"{n:2d} steps: {time.time() - start:.1f} seconds for {len(s)} pictures")
            sheet(x, len(s), f"steps{n:02d}.jpg")
    elif what == "guidance":
        for w in (0., 1., 3., 12.):
            sheet(picture(*net, [a("blue and black")] * 16, w=w, seed=1), 16, f"guidance{w:.0f}.jpg")
    else:
        steps, w = int(sys.argv[2]) if len(sys.argv) > 2 else 25, float(sys.argv[3]) if len(sys.argv) > 3 else 3.
        sheet(picture(*net, [what] * 16, steps, w), 8, "picture.jpg")
        print("saved: data/out/picture.jpg")
