"""train_controlnet.py : the ControlNet learns to follow a line drawing. The painter stays frozen.

What it needs:   torch, numpy, opencv-python, data/butterflies.tar.gz, data/text.npz, data/out/painter.pt, data/out/vae.pt
What to expect:  about one hour without a graphics card, some minutes with one

  python train_controlnet.py 5000
"""
import collections
import sys
import time

import numpy as np
import torch

from controlnet import ControlNet, Controlled, painter
from flow import loss
from pictures import DATA, load, mask_of, outline, scene, sheet, to_hint, to_net
from text import vectors
from vae import VAE

BANK = DATA / "out" / "scenes.pt"


def compressor():
    vae = VAE().eval().requires_grad_(False)
    vae.load_state_dict({k: v.float() for k, v in torch.load(DATA / "out" / "vae.pt", weights_only=True).items()})
    return vae


def bank(n=9600):
    """Many canvases with one, two or three butterflies of the same sentence, as latents. We make them only once."""
    if BANK.exists():
        return torch.load(BANK, weights_only=True)
    photos, masks, text = load()
    vae, rng = compressor(), np.random.default_rng(1)
    same = collections.defaultdict(list)
    for i, s in enumerate(text):
        same[s].append(i)
    z, lines, words = [], [], []
    for k in range(0, n, 64):
        p, d = [], []
        for _ in range(64):
            i = int(rng.integers(len(photos)))
            many = 1 if len(same[text[i]]) < 3 else int(rng.choice([1, 2, 3], p=[.6, .25, .15]))
            which = [i] + [int(q) for q in rng.choice(same[text[i]], many - 1)]
            a, m = scene(photos, masks, which, rng)
            p.append(a), d.append(outline(m)), words.append(i)
        with torch.no_grad():
            z.append(torch.cat(vae.encode(to_net(np.stack(p))), 1))
        lines.append(torch.from_numpy(np.stack(d)))
        if k % 1600 == 0:
            print(k, "canvases", flush=True)
    out = dict(z=torch.cat(z), lines=torch.cat(lines), text=vectors(text)[words])
    torch.save(out, BANK)
    return out


def fits(x, lines):
    """How much of the painted butterfly is inside of the drawing? 1 = perfect (the overlap, divided by everything together)."""
    import cv2
    o = []
    for a, l in zip(((x.clamp(-1, 1) + 1) * 127.5).byte().permute(0, 2, 3, 1).numpy(), lines):
        c, _ = cv2.findContours((l > 100).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        want = np.zeros((128, 128), np.uint8)
        cv2.drawContours(want, c, -1, 1, -1)
        got = np.zeros_like(want) if a.min() > 235 else mask_of(a)
        o.append((want & got).sum() / max(1, (want | got).sum()))
    return float(np.mean(o))


if __name__ == "__main__":
    steps, seconds = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    d = bank()
    net, size = painter()
    control = ControlNet(net)
    opt = torch.optim.AdamW(control.parameters(), 4e-4, betas=(.9, .99), weight_decay=.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-4, total_steps=steps, pct_start=.05)
    path, first, begin, log = DATA / "out" / "controlnet_state.pt", 0, time.time(), []
    if path.exists():
        s = torch.load(path, weights_only=True)
        control.load_state_dict(s["net"]), opt.load_state_dict(s["opt"]), plan.load_state_dict(s["plan"])
        first = s["step"]
    torch.manual_seed(first)
    for step in range(first + 1, steps + 1):
        i = torch.randint(0, len(d["z"]), (48,))
        middle, spread = d["z"][i].chunk(2, 1)
        picture = (middle + torch.exp(spread / 2) * torch.randn_like(middle)) / size
        words = d["text"][i]
        words = torch.where(torch.rand(48, 1) < .5, net.no_text(words), words)     # half of the time without the text, as in the paper
        mistake = loss(Controlled(net, control, to_hint(d["lines"][i].numpy())), picture, words)
        opt.zero_grad(), mistake.backward()
        torch.nn.utils.clip_grad_norm_(control.parameters(), 1.)
        opt.step(), plan.step()
        log.append(mistake.item())
        stop = time.time() - begin > seconds
        if step % 250 == 0 or stop or step == steps:
            print(f"step {step:5d} {time.time() - begin:5.0f} s   mistake {sum(log[-250:]) / len(log[-250:]):.4f}", flush=True)
            torch.save(dict(net=control.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), step=step), path)
        if stop:
            break
    if step == steps:
        torch.save({k: v.half() for k, v in control.state_dict().items()}, DATA / "out" / "controlnet.pt")
