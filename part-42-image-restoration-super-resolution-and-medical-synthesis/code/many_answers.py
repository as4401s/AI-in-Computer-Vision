"""many_answers.py : one tiny picture, and eight large ones that all fit to it.

The painter is the frozen network from part 40. The helper is a ControlNet, as in part 41. But this time it does not see a line drawing.
It sees the butterfly with only 8 x 8 pixels. With other noise at the start, we get another answer.

  python many_answers.py               paints eight answers for some butterflies that it has never seen, and shows where they disagree
  python many_answers.py train 2000    trains the helper, about 30 minutes without a graphics card

What it needs:   torch, numpy, pillow, opencv-python, and the folder of part 41 next to the folder of this part
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parents[1]
PART41 = next(p for p in (HERE.parent / "part-41-controlnet-ip-adapter-and-spatial-control", HERE.parent / "part-41") if p.exists())
sys.path.append(str(PART41 / "code"))
import controlnet                                             # noqa: E402  from part 41
from flow import loss, paint                                  # noqa: E402
from pictures import load                                     # noqa: E402
from text import vectors                                      # noqa: E402
from train_controlnet import compressor                       # noqa: E402

TINY, TEST = 8, 63


def tiny(x):
    """x: n x 3 x 128 x 128, from -1 to 1. Eight by eight pixels are left, and we show them as large squares."""
    y = nn.functional.interpolate(x, (TINY, TINY), mode="area")
    return nn.functional.interpolate(y, (128, 128), mode="nearest")


def helper(painter):
    net = controlnet.ControlNet(painter)
    net.look[0] = nn.Conv2d(3, 16, 3, 2, 1)                   # three colours instead of one line drawing
    return net


def photos():
    x, _, sentences = load()
    order = np.random.default_rng(0).permutation(len(x))      # the last 63 are only for the test
    return torch.from_numpy(x[order]).permute(0, 3, 1, 2).float() / 127.5 - 1, vectors([sentences[i] for i in order])


@torch.no_grad()
def answers(painter, net, size, vae, picture, count=8, seed=0):
    torch.manual_seed(seed)
    text = painter.no_text(torch.zeros(count, 512))           # no words
    z = paint(controlnet.Controlled(painter, net, tiny(picture[None]).repeat(count, 1, 1, 1)), (count, 4, 16, 16), text, 25, 1.)
    return vae.decoder(z * size).clamp(-1, 1)


if __name__ == "__main__":
    painter, size = controlnet.painter()
    net, vae, (x, text) = helper(painter), compressor(), photos()
    path = HERE / "data" / "out" / "many_answers.pt"
    if len(sys.argv) > 1:
        steps, begin, log = int(sys.argv[2]), time.time(), []
        torch.manual_seed(0)
        train = torch.cat([x[:-TEST], x[:-TEST].flip(-1)])
        with torch.no_grad():
            z = torch.cat([torch.cat(vae.encode(train[i:i + 64]), 1) for i in range(0, len(train), 64)])
        opt = torch.optim.AdamW(net.parameters(), 3e-4)
        for step in range(1, steps + 1):
            i = torch.randint(0, len(z), (32,))
            middle, spread = z[i].chunk(2, 1)
            picture = (middle + torch.exp(spread / 2) * torch.randn_like(middle)) / size
            mistake = loss(controlnet.Controlled(painter, net, tiny(train[i])), picture, painter.no_text(text[:32]))
            opt.zero_grad(), mistake.backward(), opt.step()
            log.append(mistake.item())
            if step % 100 == 0:
                print(f"step {step:5d} {time.time() - begin:5.0f} s   mistake {np.mean(log[-100:]):.4f}", flush=True)
        torch.save({k: v.half() for k, v in net.state_dict().items()}, path)
    else:
        net.load_state_dict({k: v.float() for k, v in torch.load(path, weights_only=True).items()})
        rows = []
        for k in (1, 7, 11, 13):
            true = x[-TEST:][k]
            y = answers(painter, net.eval(), size, vae, true)
            back = (tiny(y) - tiny(true[None])).abs().mean() * 127.5
            print(f"butterfly {k:2d}: made tiny again, the eight answers are only {back:.0f} of 255 away. But from each other, they are {(y[:, None] - y[None]).abs().mean() * 127.5 * 8 / 7:.0f} away.")
            where = y.std(0).mean(0)
            where = torch.stack([where * 2 - 1] * 3).clamp(-1, 1)
            rows.append(torch.cat([true, tiny(true[None])[0], *y, where], 2))
        out = ((torch.cat(rows, 1).permute(1, 2, 0).numpy() + 1) * 127.5).astype(np.uint8)
        cv2.imwrite(str(HERE / "data" / "out" / "many_answers.png"), out[..., ::-1])
        print("data/out/many_answers.png: the true photo, the tiny one, eight answers, and where they disagree (bright)")
