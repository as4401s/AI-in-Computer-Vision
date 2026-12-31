"""mini_vlm.py : our own small vision-language model, from the first pixel to the last word.

  picture  -> vision encoder ->  144 tokens with 128 numbers
           -> connector      ->   36 tokens with 192 numbers     (2 x 2 tokens become one, then a small MLP)
  question -> word table     ->   some tokens with 192 numbers
  both     -> language model ->   the next word, again and again

  python mini_vlm.py train 5000       learns from the tiny warehouse. It goes on where it stopped
  python mini_vlm.py more 4000        the trained network learns on, in smaller steps
  python mini_vlm.py test             500 new pictures: how often is the answer right?
  python mini_vlm.py show 3           picture number 3 with some questions and answers

What it needs:   torch, numpy, pillow. The training takes about an hour without a graphics card. data/out/mini_vlm.pt is trained already
"""
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from shelf_world import COLOURS, HERE, SHAPES, SIZE, picture

WORDS = ["<pad>", "<end>", *"0123456789", ",", "?", "where", "is", "the", "how", "many", "parcels", "what", "colour", "there", "a", "yes", "no", *COLOURS, *SHAPES]
ID = {w: i for i, w in enumerate(WORDS)}
PATCH, SEE, SPEAK, LONG = 8, 128, 192, 14                       # size of a patch, width of the encoder, width of the language model, longest text
FILE = HERE / "data/out/mini_vlm.pt"


class Block(nn.Module):
    """a transformer block: attention, then a small network. With hide=True, a token cannot look at later tokens"""

    def __init__(self, d, heads, hide=False):
        super().__init__()
        self.heads, self.hide = heads, hide
        self.n1, self.qkv, self.out = nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.n2, self.net = nn.LayerNorm(d), nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, is_causal=self.hide).transpose(1, 2).reshape(b, n, d))
        return x + self.net(self.n2(x))


class VisionEncoder(nn.Module):
    """96 x 96 pixels -> 12 x 12 patches -> 144 tokens"""

    def __init__(self):
        super().__init__()
        n = SIZE // PATCH
        self.patches = nn.Conv2d(3, SEE, PATCH, PATCH)
        self.place = nn.Parameter(torch.randn(1, n * n, SEE) * 0.3)
        self.blocks = nn.Sequential(*[Block(SEE, 4) for _ in range(3)], nn.LayerNorm(SEE))

    def forward(self, x):
        return self.blocks(self.patches(x).flatten(2).transpose(1, 2) + self.place)


class Connector(nn.Module):
    """2 x 2 neighbours become one long token (pixel shuffle), and an MLP brings it to the width of the language model"""

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(4 * SEE, SPEAK),
                                 nn.GELU(),
                                 nn.Linear(SPEAK, SPEAK))

    def forward(self, x):
        b, n, d = x.shape
        s = int(n ** 0.5)
        x = x.view(b, s // 2, 2, s // 2, 2, d)                              # rows of blocks, rows in a block, columns of blocks, columns in a block
        x = x.permute(0, 1, 3, 2, 4, 5).reshape(b, n // 4, 4 * d)
        return self.mlp(x)


class MiniVLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.see, self.connect = VisionEncoder(), Connector()
        self.words = nn.Embedding(len(WORDS), SPEAK)
        nn.init.normal_(self.words.weight, std=0.3)
        self.place = nn.Parameter(torch.randn(1, 36 + LONG, SPEAK) * 0.3)
        self.speak = nn.Sequential(*[Block(SPEAK, 6, hide=True) for _ in range(4)], nn.LayerNorm(SPEAK), nn.Linear(SPEAK, len(WORDS)))

    def forward(self, pictures, text):
        """for every token of the text: how likely is every word as the next one? There can be some questions about each picture"""
        seen = self.connect(self.see(pictures))
        x = torch.cat([seen.repeat_interleave(len(text) // len(seen), 0), self.words(text)], 1)       # first the picture, then the words
        return self.speak(x + self.place[:, :x.shape[1]])[:, 36:]


def question(rng, found):
    """a question about the picture, and the right answer"""
    c, s, x, y, _ = found[rng.integers(len(found))]
    kind = rng.random()
    if kind < 0.55:
        return f"where is the {c} {s} ?", " ".join(f"{round(x):02d}") + " , " + " ".join(f"{round(y):02d}")
    if kind < 0.7:
        return "how many parcels ?", str(len(found))
    if kind < 0.85:
        only = [f for f in found if sum(q[1] == f[1] for q in found) == 1]          # a shape that is there only once
        if only:
            f = only[rng.integers(len(only))]
            return f"what colour is the {f[1]} ?", f[0]
    if rng.random() < 0.5:
        return f"is there a {c} {s} ?", "yes"
    names = [(a, b) for a in COLOURS for b in SHAPES if (a, b) not in [f[:2] for f in found]]
    a, b = names[rng.integers(len(names))]
    return f"is there a {a} {b} ?", "no"


def batch(rng, n, each=4):
    """n pictures, and some questions about each of them"""
    pictures, texts, learn = [], torch.zeros(n * each, LONG, dtype=torch.long), torch.zeros(n * each, LONG, dtype=torch.bool)
    for i in range(n):
        im, found = picture(rng)
        pictures.append(im)
        for k in range(i * each, (i + 1) * each):
            q, a = question(rng, found)
            q, a = [ID[w] for w in q.split()], [ID[w] for w in a.split()] + [1]
            texts[k, :len(q) + len(a)] = torch.tensor(q + a)
            learn[k, len(q) - 1:len(q) + len(a) - 1] = True                         # only the answer counts, not the question
    return torch.from_numpy(np.stack(pictures)).permute(0, 3, 1, 2) * 2 - 1, texts, learn


def train(steps, seconds=1e9, more=False):
    torch.manual_seed(0)
    net, rate = (load().train(), 3e-4) if more else (MiniVLM(), 6e-4)
    opt = torch.optim.AdamW(net.parameters(), rate, weight_decay=0.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, steps, pct_start=0.05)
    rng, start, t0 = np.random.default_rng(int(more)), 0, time.time()
    half = FILE.with_suffix(".half")
    if half.exists():
        s = torch.load(half, weights_only=False)
        net.load_state_dict(s["net"]), opt.load_state_dict(s["opt"]), plan.load_state_dict(s["plan"])
        rng, start = s["rng"], s["step"]
    for i in range(start, steps):
        x, text, learn = batch(rng, 48)
        out = net(x, text)
        loss = F.cross_entropy(out[:, :-1][learn[:, :-1]], text[:, 1:][learn[:, :-1]])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        plan.step()
        if i % 100 == 0:
            print(f"step {i:5d}   loss {loss.item():.3f}   {time.time() - t0:.0f} s", flush=True)
        if i % 500 == 499 or time.time() - t0 > seconds or i == steps - 1:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), plan=plan.state_dict(), rng=rng, step=i + 1), half)
            if time.time() - t0 > seconds:
                return print("stopped at step", i + 1)
    torch.save(net.state_dict(), FILE)
    half.unlink()


def load():
    net = MiniVLM()
    net.load_state_dict(torch.load(FILE, weights_only=True))
    return net.eval()


@torch.no_grad()
def answer(net, im, q):
    """writes the answer word by word: the most likely word goes back in, and the network reads everything again"""
    text = [ID[w] for w in q.split()]
    n = len(text)
    x = torch.from_numpy(im).permute(2, 0, 1)[None] * 2 - 1
    while len(text) < LONG:
        word = int(net(x, torch.tensor([text]))[0, -1].argmax())
        if word == ID["<end>"]:
            break
        text.append(word)
    return " ".join(WORDS[w] for w in text[n:])


def point(a):
    """"3 6 , 6 8" -> (36, 68)"""
    try:
        x, y = a.replace(" ", "").split(",")
        return int(x), int(y)
    except ValueError:
        return None


if __name__ == "__main__":
    if sys.argv[1] in ("train", "more"):
        train(int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 1e9, sys.argv[1] == "more")
        sys.exit()
    net = load()
    parts = {"vision encoder": net.see, "connector": net.connect, "word table": net.words, "language model": net.speak}
    print("   ".join(f"{k} {sum(p.numel() for p in m.parameters()):,}" for k, m in parts.items()))
    rng = np.random.default_rng(1000)
    if sys.argv[1] == "test":
        right, total, far = {}, {}, []
        for _ in range(500):
            im, found = picture(rng)
            q, a = question(rng, found)
            got, kind = answer(net, im, q), q.split()[0]
            if kind == "where":
                c, s = q.split()[3:5]
                f, p = next(f for f in found if f[:2] == (c, s)), point(got)
                d = np.hypot(p[0] - f[2], p[1] - f[3]) if p else 99
                far.append(d)
                ok = d < f[4] * 0.8                                     # the point is on the parcel
            else:
                ok = got == a
            right[kind], total[kind] = right.get(kind, 0) + ok, total.get(kind, 0) + 1
        for k in total:
            print(f"{k:6s} {right[k]:3d} of {total[k]:3d} right")
        print(f"a point is {np.median(far):.1f} pixels away from the middle of the parcel (median)")
    else:
        for _ in range(int(sys.argv[2]) + 1):
            im, found = picture(rng)
        for q in [f"where is the {f[0]} {f[1]} ?" for f in found] + ["how many parcels ?", "is there a green tube ?"]:
            print(f"{q:32s} {answer(net, im, q)}")
        print("really there:", ", ".join(f"{f[0]} {f[1]} at {f[2]:.0f} , {f[3]:.0f}" for f in found))
