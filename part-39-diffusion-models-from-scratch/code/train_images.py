"""train_images.py : the network learns to see the noise. In every step: take pictures, add noise, and ask which noise it was.

What it needs:   torch, numpy, the internet for the first time (75 MB)
What to expect:  one to two hours without a graphics card, about ten minutes with one, for each of the two networks

  python train_images.py small 14000
  python train_images.py blood 8000
"""
import copy
import sys
import time

import torch

from diffusion import loss
from pictures import DATA, load
from unet import UNet, count

if __name__ == "__main__":
    what, steps = sys.argv[1], int(sys.argv[2])
    seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9            # stop after so many seconds, and go on later
    pictures, labels = load(what)
    net = UNet(3, 32, 8) if what == "blood" else UNet(1, 32, 20)
    slow = copy.deepcopy(net)                                             # a second copy that moves slowly: its pictures are cleaner
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.05)
    path, first, begin, log = DATA / "out" / f"{what}_state.pt", 0, time.time(), []
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        s = torch.load(path)
        net.load_state_dict(s["net"]), slow.load_state_dict(s["slow"]), opt.load_state_dict(s["opt"]), plan.load_state_dict(s["plan"])
        first = s["step"]
    print(f"{what}: {len(pictures):,} pictures, {count(net):,} learned numbers, from step {first}", flush=True)
    torch.manual_seed(first)
    for step in range(first + 1, steps + 1):
        i = torch.randint(0, len(pictures), (64,))
        x, y = pictures[i], labels[i].clone()
        y[torch.rand(64) < .1] = net.none                                # one of ten times, the network does not get the label
        mistake = loss(net, x, y)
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
        torch.save({k: v.half() for k, v in slow.state_dict().items()}, DATA / "out" / f"{what}.pt")
