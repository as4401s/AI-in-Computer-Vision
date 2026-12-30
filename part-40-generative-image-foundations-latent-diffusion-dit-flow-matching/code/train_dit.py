"""train_dit.py : the Diffusion Transformer learns the way from noise to a latent. It never sees a pixel.

What it needs:   torch, data/pictures.tar.gz, data/text.npz, data/out/vae_full.pt (from train_vae.py)
What to expect:  about one hour without a graphics card, some minutes with one

  python train_dit.py 8000
"""
import copy
import sys
import time

import torch

from dit import DiT, count
from flow import loss
from pictures import DATA, load, to_net
from text import vectors
from vae import VAE


def latents():
    """All pictures, and all of them mirrored, as latents. We calculate them only once."""
    file = DATA / "out" / "latents.pt"
    if file.exists():
        return torch.load(file, weights_only=True)
    pictures, text = load()
    vae = VAE()
    vae.load_state_dict({k: v.float() for k, v in torch.load(DATA / "out" / "vae_full.pt", weights_only=True).items()})
    with torch.no_grad():
        both = [torch.cat([torch.cat(vae.encode(to_net(q)), 1) for q in x.split(50)]) for x in (pictures, pictures.flip(3))]
    out = dict(z=torch.stack(both), text=vectors(text), butterflies=sum("butterfly" in s for s in text), kind=torch.tensor([colour_of(s) for s in text]))
    out["size"] = out["z"][:, :, :4].std()                                  # one number: how large are the latents?
    torch.save(out, file)
    return out


def colour_of(sentence):
    """The last colour of the sentence, as a number: a black and BLUE butterfly."""
    from text import COLOURS
    words = sentence.split()
    return COLOURS.index(words[-2]) if words[-2] in COLOURS else -1


if __name__ == "__main__":
    steps, seconds = int(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    d = latents()
    z, text, n, size = d["z"], d["text"], d["butterflies"], d["size"]
    often = torch.bincount(d["kind"][:n], minlength=8).float()
    weight = often[d["kind"][:n]] ** -.5                                    # rare colours a little more often
    net = DiT()
    slow = copy.deepcopy(net)                                               # a second copy that moves slowly, as in part 39
    opt = torch.optim.AdamW(net.parameters(), 6e-4, betas=(.9, .99), weight_decay=.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 6e-4, total_steps=steps, pct_start=.05)
    path, first, begin, log = DATA / "out" / "dit_state.pt", 0, time.time(), []
    if path.exists():
        s = torch.load(path, weights_only=True)
        net.load_state_dict(s["net"]), slow.load_state_dict(s["slow"]), opt.load_state_dict(s["opt"]), plan.load_state_dict(s["plan"])
        first = s["step"]
    print(f"{z.shape[1]:,} pictures, {count(net):,} learned numbers, from step {first}", flush=True)
    torch.manual_seed(first)
    for step in range(first + 1, steps + 1):
        i = torch.cat([torch.multinomial(weight, 32, True), torch.randint(n, z.shape[1], (32,))])      # half butterflies, half blood cells
        middle, spread = z[torch.randint(0, 2, (64,)), i].chunk(2, 1)
        picture = (middle + torch.exp(spread / 2) * torch.randn_like(middle)) / size
        words = text[i]
        words = torch.where(torch.rand(64, 1) < .1, net.no_text(words), words)                          # one of ten times without the text
        mistake = loss(net, picture, words)
        opt.zero_grad(), mistake.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step(), plan.step()
        with torch.no_grad():
            for a, b in zip(slow.parameters(), net.parameters()):
                a.lerp_(b, .002 if step > 2000 else .02)
        log.append(mistake.item())
        stop = time.time() - begin > seconds
        if step % 500 == 0 or stop or step == steps:
            print(f"step {step:5d} {time.time() - begin:5.0f} s   mistake {sum(log[-500:]) / len(log[-500:]):.4f}", flush=True)
            torch.save(dict(net=net.state_dict(), slow=slow.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), step=step), path)
        if stop:
            break
    if step == steps:
        torch.save({**{k: v.half() for k, v in slow.state_dict().items()}, "size": size}, DATA / "out" / "dit.pt")
