"""train_vae.py : the compressor learns to make a small latent, and to make the picture again.

What it needs:   torch, torchvision, data/pictures.tar.gz
What to expect:  about one hour without a graphics card, some minutes with one

  python train_vae.py full 4000         # all four losses. The patch-GAN starts after half of the steps
  python train_vae.py pixels 4000       # only the pixels and the KL: for the comparison
"""
import sys
import time

import torch
import torch.nn.functional as F

from pictures import DATA, load, sheet, to_net
from vae import VAE, Perceptual, count, kl, patch_gan

if __name__ == "__main__":
    what, steps = sys.argv[1], int(sys.argv[2])
    seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9            # stop after so many seconds, and go on later
    pictures, text = load()
    first_blood = next(i for i, s in enumerate(text) if s.startswith("a blood"))
    vae, judge = VAE(), patch_gan()
    see = Perceptual() if what == "full" else None
    opt, opt2 = torch.optim.AdamW(vae.parameters(), 1e-3, betas=(.5, .9)), torch.optim.AdamW(judge.parameters(), 4e-4, betas=(.5, .9))
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.05)
    path, first, begin, log = DATA / "out" / f"vae_{what}_state.pt", 0, time.time(), []
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        s = torch.load(path, weights_only=True)
        vae.load_state_dict(s["vae"]), judge.load_state_dict(s["judge"]), opt.load_state_dict(s["opt"]), opt2.load_state_dict(s["opt2"]), plan.load_state_dict(s["plan"])
        first = s["step"]
    print(f"{what}: {len(pictures):,} pictures, {count(vae):,} learned numbers, from step {first}", flush=True)
    torch.manual_seed(first)
    for step in range(first + 1, steps + 1):
        i = torch.cat([torch.randint(0, first_blood, (4,)), torch.randint(first_blood, len(pictures), (4,))])      # four butterflies and four cells
        x = to_net(pictures[i])
        x = torch.where(torch.rand(8, 1, 1, 1) < .5, x, x.flip(3))        # every second picture is mirrored
        y, middle, spread = vae(x)
        parts = [F.l1_loss(y, x), kl(middle, spread)]
        mistake = parts[0] + 1e-4 * parts[1]
        if what == "full":
            parts.append(see(y, x))
            mistake = mistake + .5 * parts[2]
            if step > steps // 2:
                parts.append(-judge(y).mean())                             # the decoder wants to hear "real"
                mistake = mistake + .02 * parts[3]
        opt.zero_grad(), mistake.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.)
        opt.step(), plan.step()
        if what == "full" and step > steps // 2 - 200:
            wrong = F.relu(1 - judge(x)).mean() + F.relu(1 + judge(y.detach())).mean()     # the judge learns: real above 1, ours below -1
            opt2.zero_grad(), wrong.backward(), opt2.step()
        log.append([p.item() for p in parts[:3]] + [0.] * (3 - len(parts[:3])))
        stop = time.time() - begin > seconds
        if step % 250 == 0 or stop or step == steps:
            m = torch.tensor(log[-250:]).mean(0).tolist()
            print(f"step {step:5d} {time.time() - begin:5.0f} s   pixels {m[0]:.4f}   kl {m[1]:.2f}   perceptual {m[2]:.4f}", flush=True)
            torch.save(dict(vae=vae.state_dict(), judge=judge.state_dict(), opt=opt.state_dict(), opt2=opt2.state_dict(), plan=plan.state_dict(), step=step), path)
        if stop:
            break
    if step == steps:
        torch.save({k: v.half() for k, v in vae.state_dict().items()}, DATA / "out" / f"vae_{what}.pt")
        with torch.no_grad():
            x = to_net(pictures[[0, 2, 11, 15, 38, 58, first_blood + 5, first_blood + 700]])
            sheet(torch.cat([x, vae(x)[0]]), 8, f"vae_{what}.jpg")
