"""Our own small robot model (VLA): a picture and a sentence go in, the next 16 movements come out.

  frozen   the eye and the words of SmolVLM-256M (Hugging Face, Apache 2.0)
  trained  an action expert with 5.2 million numbers. It learns with flow matching, the idea of pi-zero (Black and others, 2024)

The expert also points at the cup and at the bin before it plans. In our training, that made the plans much better, much earlier.

What it needs:   torch, transformers, safetensors, pillow. 0.5 GB for SmolVLM. No graphics card.
How to run it:   python small_vla.py ask ../data/robot/test_0003.jpg "Put the blue cup in the bin."
                 python small_vla.py test                 the plans for 60 pictures of tables that it has never seen, about 3 minutes
                 python small_vla.py train 300            train a new expert with our 960 pictures, about 25 minutes
                 python small_vla.py info                 how many numbers has the expert?

The numbers: the hand has three numbers for its place (right, up, to the front; 1 is 30 cm) and one for the fingers (1 open, 0 closed).
"""
import json
import os
import random
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
COLOURS = ["red", "blue", "yellow"]
SENTENCES = ["Put the {} cup in the bin.", "The {} one goes in the bin, please.", "Take the {} cup and drop it into the bin.", "Can you put the {} cup into the bin?"]
STEPS, ACTION, WORDS = 16, 4, 24          # 16 movements at 10 per second, 4 numbers each, and at most 24 words


class Layer(nn.Module):
    """The movements look at each other, then at the picture and the words, and then every one thinks for itself."""

    def __init__(self, d, heads=4):
        super().__init__()
        self.a = nn.MultiheadAttention(d, heads, batch_first=True)
        self.c = nn.MultiheadAttention(d, heads, batch_first=True)
        self.f = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.n = nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        self.t = nn.Linear(d, d)

    def forward(self, x, seen, tau):
        x = x + self.t(tau)[:, None]
        y = self.n[0](x)
        x = x + self.a(y, y, y, need_weights=False)[0]
        x = x + self.c(self.n[1](x), seen, seen, need_weights=False)[0]
        return x + self.f(self.n[2](x))


class Expert(nn.Module):
    """The action expert: it gets a mix of noise and plan, and says in which direction the plan is."""

    def __init__(self, d=256, layers=4, eye=128, word=576):
        super().__init__()
        self.act = nn.Linear(ACTION, d)                                  # one movement becomes one token
        self.when = nn.Parameter(torch.randn(STEPS, d) * .02)            # first, second, third movement ...
        self.hand = nn.Linear(4, d)                                      # where is the hand now?
        self.eye = nn.Linear(4 * eye, d)                                 # 2 x 2 pieces of the picture become one token
        self.place = nn.Linear(32, d)                                    # and where in the picture is it?
        row, col = torch.meshgrid((torch.arange(16) + .5) / 8 - 1, (torch.arange(16) + .5) / 8 - 1, indexing="ij")
        waves = torch.stack([row, col], -1)[..., None] * (torch.arange(1, 9) * 1.5708)
        self.register_buffer("grid", torch.cat([waves.sin(), waves.cos()], -1).reshape(256, 32))
        self.register_buffer("xy", torch.stack([col, row], -1).reshape(256, 2))
        self.big = nn.Parameter(torch.ones(2))
        self.word, self.wp, self.nc = nn.Linear(word, d), nn.Parameter(torch.randn(1, WORDS, d) * .02), nn.LayerNorm(d)
        self.ask, self.key = nn.Linear(d, 2 * d), nn.Linear(d, d)        # the words ask two questions: where is the cup, where is the bin?
        self.spot = nn.Sequential(nn.Linear(2 + d, d), nn.GELU(), nn.Linear(d, 2))
        self.near = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
        self.tau = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
        self.L = nn.ModuleList(Layer(d) for _ in range(layers))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ACTION))

    def look(self, seen, words, hand):
        """Point first: a map over the 256 pieces of the picture, and from it two places on the table."""
        b = len(seen)
        eye = seen.view(b, 16, 2, 16, 2, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, 256, -1)
        eye = self.nc(self.eye(eye) + self.place(self.grid))
        words = self.nc(self.word(words) + self.wp)
        ask = self.ask(words.mean(1)).view(b, 2, -1)
        self.map = (ask @ self.key(eye).transpose(1, 2) / 16).softmax(-1)
        xy = self.map @ self.xy
        self.point = self.spot(torch.cat([xy, self.map @ eye], -1)) + xy * self.big
        there, here = self.point.detach(), hand[:, None].expand(b, 2, 4)
        return torch.cat([eye, words, self.near(torch.cat([there, there - here[..., [0, 2]], here], -1) * 2)], 1)

    def forward(self, mix, tau, seen, words, hand, small_hand=None):
        """small_hand: the place of the hand, minus the average, divided by the spread."""
        context = self.look(seen, words, hand)
        f = tau.flatten()[:, None] * 1000 * torch.exp(-torch.arange(32) / 32 * 9.2)
        t = self.tau(torch.cat([f.sin(), f.cos()], 1))
        x = torch.cat([self.act(mix) + self.when, self.hand(hand if small_hand is None else small_hand)[:, None]], 1)
        for layer in self.L:
            x = layer(x, context, t)
        return self.out(x[:, :-1])


class Robot:
    """The frozen eye, the frozen words, and the expert."""

    def __init__(self, new=False):
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        big = AutoModelForImageTextToText.from_pretrained(NAME, dtype=torch.float32).eval()
        self.vision, self.text, self.tok = big.model.vision_model, big.model.text_model, AutoTokenizer.from_pretrained(NAME)
        s = torch.load(os.path.join(DATA, "out", "small_vla.pt"))
        self.mean, self.directions, self.spread = s["eye_mean"].float(), s["eye_directions"].float(), s["eye_spread"].float()
        self.hand_mean, self.hand_spread, self.size = s["hand_mean"], s["hand_spread"], s["size"]
        self.expert = Expert()
        if not new:
            self.expert.load_state_dict({k: v.float() for k, v in s["expert"].items()})
        self.expert.eval()

    @torch.inference_mode()
    def see(self, files, batch=4):
        """1024 patches for every picture. We keep only the 128 most important directions of their 768 numbers (PCA)."""
        out = []
        for a in range(0, len(files), batch):
            x = np.stack([np.asarray(Image.open(f).convert("RGB").resize((512, 512)), np.float32) / 127.5 - 1 for f in files[a:a + batch]])
            patches = self.vision(pixel_values=torch.from_numpy(x).permute(0, 3, 1, 2)).last_hidden_state
            out.append((patches - self.mean) @ self.directions.T / self.spread)
        return torch.cat(out)

    @torch.inference_mode()
    def hear(self, sentences):
        """Every word of a sentence becomes 576 numbers that also know the other words."""
        out = torch.zeros(len(sentences), WORDS, 576)
        for k, s in enumerate(sentences):
            h = self.text(**self.tok(s, return_tensors="pt")).last_hidden_state[0]
            out[k, :len(h)] = h / WORD_SPREAD
        return out

    @torch.inference_mode()
    def plan(self, seen, words, hand, steps=10):
        """From noise to a plan in ten small steps. We start in the middle of the noise, at zero: then the robot always takes its most normal way."""
        hand = torch.as_tensor(hand, dtype=torch.float32)
        x = torch.zeros(len(hand), STEPS, ACTION)
        for k in range(steps):
            x = x + self.expert(x, torch.full((len(hand), 1, 1), k / steps), seen, words, hand, (hand - self.hand_mean) / self.hand_spread) / steps
        return (x * self.size).numpy()


WORD_SPREAD = 1.596338          # the spread of these numbers in our sentences


def loss_of(robot, plan, seen, words, hand, places):
    """Flow matching, the five lines of the video, and the pointing."""
    small = (hand - robot.hand_mean) / robot.hand_spread
    expert = lambda mix, tau, seen, words, hand: robot.expert(mix, tau, seen, words, hand, small)
    noise = torch.randn_like(plan)
    tau = torch.rand(len(plan), 1, 1)
    mix = tau * plan + (1 - tau) * noise
    guess = expert(mix, tau, seen, words, hand)
    loss = ((guess - (plan - noise)) ** 2).mean()
    return loss, ((robot.expert.point - places) ** 2).mean() * 8


def load(split):
    with open(os.path.join(DATA, "robot.json")) as f:
        return [d for d in json.load(f) if d["split"] == split]


def path(d):
    return os.path.join(DATA, "robot", d["file"])


def lowest(plan, hand):
    """Where does the hand touch the ground of its plan? There it closes the fingers around the cup."""
    k = plan[:, 1].argmin()
    return plan[k, 0] + hand[0], plan[k, 2] + hand[2], plan[k, 1] + hand[1]


def test(robot, n=60):
    """The hand has 1.65 cm on each side. If the plan is further off, the cup falls over."""
    rows = [(d, c) for d in load("test") for c in d["plans"] if d["hand"][1] > .42]
    rows = [r for r in rows if np.hypot(r[0]["cups"][r[1]][0] - r[0]["hand"][0], r[0]["cups"][r[1]][1] - r[0]["hand"][2]) < .6]
    rows = random.Random(0).sample(rows, n)
    seen, words = robot.see([path(d) for d, _ in rows]), robot.hear([SENTENCES[0].format(c) for _, c in rows])
    plans, off, wrong = robot.plan(seen, words, [d["hand"] for d, _ in rows]), [], 0
    for (d, c), p in zip(rows, plans):
        x, z, _ = lowest(p, d["hand"])
        far = {k: np.hypot(x - v[0], z - v[1]) * 30 for k, v in d["cups"].items()}
        off.append(far[c])
        wrong += min(far, key=far.get) != c
    point = np.hypot(*(robot.expert.point[:, 0].detach().numpy() - np.array([d["cups"][c] for d, c in rows])).T) * 30
    print(f"{n} plans on new tables")
    print(f"the pointing is {np.median(point):.1f} cm off (the middle one of all)")
    print(f"the grasp is    {np.median(off):.1f} cm off, and {sum(v < 1.65 for v in off)} of {n} are exact enough")
    print(f"it goes to the wrong cup: {wrong} times")


def ask(robot, file, sentence):
    """One picture, one sentence: the plan in centimetres, and a picture of where the model looks."""
    d = next(d for d in load("test") + load("train") if d["file"] == os.path.basename(file))
    p = robot.plan(robot.see([file]), robot.hear([sentence]), [d["hand"]])[0]
    print("step   right      up   front   fingers")
    for k in range(1, STEPS, 2):
        print(f"{k + 1:4d}{p[k, 0] * 30:8.1f}{p[k, 1] * 30:8.1f}{p[k, 2] * 30:8.1f}   {'open' if p[k, 3] > 0 else 'closed'}")
    im = Image.open(file).convert("RGB")
    over = Image.new("RGB", im.size)
    draw = ImageDraw.Draw(over)
    for i, v in enumerate(robot.expert.map[0, 0].tolist()):
        x, y = i % 16 * 32, i // 16 * 32
        draw.rectangle([x, y, x + 31, y + 31], fill=(0, int(255 * min(1, v * 3)), 0))
    Image.blend(im, over, .4).save("where_it_looks.png")
    print("where_it_looks.png shows where it points")


def train(robot, steps, batch=32):
    """A new expert, with 960 pictures. For the video, we used 6,200 pictures and more than 5,000 steps."""
    data, rng = load("train"), random.Random(0)
    print("the eye looks at", len(data), "pictures, once")
    seen = robot.see([path(d) for d in data])
    words = {(c, k): robot.hear([s.format(c)])[0] for c in COLOURS for k, s in enumerate(SENTENCES)}
    robot.expert.train()
    opt = torch.optim.AdamW(robot.expert.parameters(), 8e-4, weight_decay=.05)
    ease, t0 = torch.optim.lr_scheduler.OneCycleLR(opt, 8e-4, steps, pct_start=.06), time.time()
    for step in range(steps):
        pick = [(i, rng.choice(list(data[i]["plans"]))) for i in rng.choices(range(len(data)), k=batch)]
        plan = torch.tensor([rng.choice(data[i]["plans"][c]) for i, c in pick], dtype=torch.float32)
        plan[..., 3] = plan[..., 3] * 2 - 1                              # fingers: 1 open, -1 closed
        places = torch.tensor([[data[i]["cups"][c], data[i]["bin"]] for i, c in pick])
        flow, point = loss_of(robot, plan / robot.size, seen[[i for i, _ in pick]], torch.stack([words[c, rng.randrange(len(SENTENCES))] for _, c in pick]), torch.tensor([data[i]["hand"] for i, _ in pick]), places)
        opt.zero_grad()
        (flow + point).backward()
        nn.utils.clip_grad_norm_(robot.expert.parameters(), 1.0)
        opt.step(), ease.step()
        if step % 25 == 24:
            print(f"step {step + 1:5d}   flow {flow.item():.3f}   pointing {point.item():.3f}   {time.time() - t0:.0f} s", flush=True)
    robot.expert.eval()
    test(robot)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "info"
    torch.manual_seed(0)
    if mode == "info":
        print(f"the action expert has {sum(p.numel() for p in Expert().parameters()) / 1e6:.1f} million numbers")
    elif mode == "ask":
        ask(Robot(), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else SENTENCES[0].format("red"))
    elif mode == "test":
        test(Robot())
    elif mode == "train":
        train(Robot(new=True), int(sys.argv[2]) if len(sys.argv) > 2 else 300)
