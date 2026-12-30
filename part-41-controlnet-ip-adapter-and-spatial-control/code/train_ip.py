"""train_ip.py : the IP-Adapter learns to look at an example picture. The painter stays frozen, and there is no line drawing here.

What it needs:   torch, numpy, opencv-python, data/butterflies.tar.gz, data/text.npz, data/examples.npz, data/out/painter.pt, data/out/vae.pt
What to expect:  about 40 minutes without a graphics card

  python train_ip.py 4000

data/examples.npz holds 512 numbers for every photo, from the picture half of CLIP (openai/clip-vit-base-patch32).
"""
import sys
import time

import numpy as np
import torch

from controlnet import Controlled, painter
from flow import loss
from ip_adapter import IPAdapter
from pictures import DATA, load, to_net
from text import vectors
from train_controlnet import compressor

TEST = 63                                                     # the last 63 photos are only for the test


def examples():
    return torch.from_numpy(np.load(DATA / "examples.npz")["vectors"]).float()


def bank():
    """All photos and their mirror pictures, as latents. We make them only once."""
    path = DATA / "out" / "photos.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    photos, _, sentences = load()
    order = np.random.default_rng(0).permutation(len(photos))[:-TEST]
    vae, z = compressor(), []
    for x in (photos[order], photos[order][:, :, ::-1]):
        for i in range(0, len(x), 64):
            with torch.no_grad():
                z.append(torch.cat(vae.encode(to_net(np.ascontiguousarray(x[i:i + 64]))), 1))
    out = dict(z=torch.cat(z), text=vectors(sentences)[order].repeat(2, 1), example=examples()[order].repeat(2, 1))
    torch.save(out, path)
    return out


if __name__ == "__main__":
    steps, seconds = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    d, (net, size) = bank(), painter()
    z, text, example = d["z"], d["text"], d["example"]
    adapter = IPAdapter(net)
    opt = torch.optim.AdamW(adapter.parameters(), 3e-4, betas=(.9, .99), weight_decay=.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=.05)
    path, first, begin, log = DATA / "out" / "ip_state.pt", 0, time.time(), []
    if path.exists():
        s = torch.load(path, weights_only=True)
        adapter.load_state_dict(s["net"]), opt.load_state_dict(s["opt"]), plan.load_state_dict(s["plan"])
        first = s["step"]
    torch.manual_seed(first)
    for step in range(first + 1, steps + 1):
        i = torch.randint(0, len(z), (48,))
        middle, spread = z[i].chunk(2, 1)
        picture = (middle + torch.exp(spread / 2) * torch.randn_like(middle)) / size
        words, look, r = text[i], example[i], torch.rand(48, 1)
        words = torch.where((r < .05) | (r > .95), net.no_text(words), words)     # 5 % without the text,
        look = torch.where((r < .05) | ((r > .05) & (r < .1)), torch.zeros_like(look), look)      # 5 % without the example, 5 % without both
        mistake = loss(Controlled(net, adapter=adapter, example=look), picture, words)
        opt.zero_grad(), mistake.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
        opt.step(), plan.step()
        log.append(mistake.item())
        stop = time.time() - begin > seconds
        if step % 250 == 0 or stop or step == steps:
            print(f"step {step:5d} {time.time() - begin:5.0f} s   mistake {sum(log[-250:]) / len(log[-250:]):.4f}", flush=True)
            torch.save(dict(net=adapter.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), step=step), path)
        if stop:
            break
    if step == steps:
        torch.save({k: v.half() for k, v in adapter.state_dict().items()}, DATA / "out" / "ip_adapter.pt")
