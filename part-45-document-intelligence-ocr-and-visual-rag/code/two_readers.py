"""Two ways to read a crumpled label, trained on the same labels: step by step, and end to end.

Reader 1, a pipeline as in classical OCR:  find the ink -> cut out every digit -> read every digit -> join them
Reader 2, end to end:                      the whole picture goes in, and the number is written, one digit after the other

What it needs:   numpy, pillow, torch (no graphics card)
How to run it:   python two_readers.py test          test the trained readers from data/out
                 python two_readers.py sure          believe only the labels where every digit is sure enough
                 python two_readers.py train         train both again (about 25 minutes)
What to expect:  on flat labels both are good. The more the paper is crumpled, the more the pipeline loses.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from crumpled_labels import HIGH, LONGEST, WIDE, batch, crumple

OUT = Path(__file__).parent.parent / "data" / "out"
START, END = 10, 11                       # two extra tokens: "start writing" and "I'm done"


# ---------------------------------------------------------------- reader 1: the pipeline
def find_ink(paper):
    """Stage 1. Otsu's method finds the best limit between dark and bright. Everything darker is ink."""
    count, edge = np.histogram(paper, 64, (0, 1))
    p, middle = count / count.sum(), (edge[1:] + edge[:-1]) / 2
    w, m = np.cumsum(p), np.cumsum(p * middle)
    between = (m[-1] * w - m) ** 2 / np.maximum(w * (1 - w), 1e-9)
    return paper < edge[1:][between[:-1].argmax()]


def cut(ink):
    """Stage 2. Pixels that touch each other are one piece. Every piece that is big enough is one digit, from left to right."""
    seen, boxes = np.zeros_like(ink), []
    for y0, x0 in zip(*np.nonzero(ink)):
        if seen[y0, x0]:
            continue
        stack, ys, xs = [(y0, x0)], [], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            ys.append(y), xs.append(x)
            for v, u in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= v < ink.shape[0] and 0 <= u < ink.shape[1] and ink[v, u] and not seen[v, u]:
                    seen[v, u] = True
                    stack.append((v, u))
        if max(ys) - min(ys) >= 10 and len(ys) >= 25:
            boxes.append((min(xs), min(ys), max(xs) + 1, max(ys) + 1))
    return sorted(boxes)


def crops(paper, boxes):
    """Every box becomes a small picture of 32 x 24 pixels."""
    t = torch.from_numpy(np.asarray(paper, np.float32))[None, None]
    return torch.cat([F.interpolate(t[:, :, b[1]:b[3], b[0]:b[2]], (32, 24), mode="bilinear") for b in boxes])


class DigitReader(nn.Sequential):
    """Stage 3. A small convolutional network: one digit goes in, ten scores come out."""

    def __init__(self):
        super().__init__(nn.Conv2d(1, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
                         nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(), nn.Flatten(), nn.Linear(128 * 4 * 3, 10))


def pipeline(model, paper):
    """All stages, one behind the other. Returns the number, and the boxes."""
    boxes = cut(find_ink(paper))
    if not boxes:
        return "", boxes
    digits = model(crops(paper, boxes)).argmax(1)                  # stage 3: read
    return "".join(str(int(d)) for d in digits), boxes             # stage 4: join


# ---------------------------------------------------------------- reader 2: end to end
class EndToEnd(nn.Module):
    """An eye that turns the picture into 144 tokens, and a mouth that writes digits and looks at these tokens."""

    def __init__(self, d=128):
        super().__init__()
        self.eye = nn.Sequential(nn.Conv2d(1, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(),
                                 nn.Conv2d(64, d, 3, 2, 1))                                # 48 x 192 -> 6 x 24 tokens
        self.where = nn.Parameter(torch.randn(1, 144, d) * .02)
        self.think = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 384, 0, "gelu", batch_first=True, norm_first=True), 3)
        self.words = nn.Embedding(12, d)
        self.order = nn.Parameter(torch.randn(1, LONGEST + 1, d) * .02)
        self.write = nn.TransformerDecoder(nn.TransformerDecoderLayer(d, 4, 384, 0, "gelu", batch_first=True, norm_first=True), 2)
        self.last = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 12))

    def look(self, papers):
        return self.think(self.eye(papers).flatten(2).transpose(1, 2) + self.where)

    def forward(self, tokens, so_far):
        """The scores for the next digit, at every place of the text so far."""
        n = so_far.shape[1]
        later = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)                          # no peeking at later digits
        return self.last(self.write(self.words(so_far) + self.order[:, :n], tokens, tgt_mask=later))

    @torch.inference_mode()
    def read(self, papers):
        """Write one digit after the other, until every row has said END. Returns the numbers and how sure it was of every digit."""
        tokens = self.look(papers)
        row = torch.full((len(papers), 1), START)
        sure = []
        for _ in range(LONGEST + 1):
            p = self(tokens, row)[:, -1].softmax(-1)
            digit = p.argmax(-1)
            row = torch.cat([row, digit[:, None]], 1)
            sure.append(p.max(-1).values)
        out = ["".join(str(int(v)) for v in r[1:(r == END).nonzero()[0]]) if (r == END).any() else "" for r in row]
        return out, torch.stack(sure, 1)


def targets(numbers):
    """'4827' becomes START 4 8 2 7 END END END END."""
    t = torch.full((len(numbers), LONGEST + 2), END)
    t[:, 0] = START
    for i, s in enumerate(numbers):
        t[i, 1:len(s) + 1] = torch.tensor([int(c) for c in s])
    return t


def train(steps=5000, seed=0):
    """Both readers see the same crumpled labels."""
    rng, make = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    one, two = DigitReader(), EndToEnd()
    print("numbers to learn: digit reader", sum(p.numel() for p in one.parameters()), " end to end", sum(p.numel() for p in two.parameters()))
    opt1 = torch.optim.AdamW(one.parameters(), 1e-3)
    opt2 = torch.optim.AdamW(two.parameters(), 6e-4, weight_decay=.02)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt2, 1e-3, steps, pct_start=.1)
    for step in range(1, steps + 1):
        papers, numbers = batch(64, rng)
        strength = torch.rand(64, generator=make) * min(1, step / (steps * .4))            # first flat, then more and more folds
        papers = crumple(papers, strength, make)
        t = targets(numbers)
        loss = F.cross_entropy(two(two.look(papers), t[:, :-1]).transpose(1, 2), t[:, 1:])
        opt2.zero_grad(), loss.backward()
        nn.utils.clip_grad_norm_(two.parameters(), 1)
        opt2.step(), plan.step()
        if step % 4 == 0:                                                                  # the digit reader learns from digits that were cut correctly
            x, y = [], []
            for p, s in zip(papers[:, 0].numpy(), numbers):
                boxes = cut(find_ink(p))
                if len(boxes) == len(s):
                    x.append(crops(p, boxes)), y.extend(int(c) for c in s)
            if x:
                l1 = F.cross_entropy(one(torch.cat(x)), torch.tensor(y))
                opt1.zero_grad(), l1.backward(), opt1.step()
        if step % 250 == 0:
            print("step", step, " loss end to end", round(loss.item(), 3), " loss digit reader", round(l1.item(), 3), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.half() for k, v in one.state_dict().items()}, OUT / "digit_reader.pt")
    torch.save({k: v.half() for k, v in two.state_dict().items()}, OUT / "end_to_end.pt")


def how_sure(n=400, seed=501):
    """If we only believe a label when every digit is sure enough: how many go through, and how many of them are wrong?"""
    two, right, least = load()[1], [], []
    for strength in (0, .25, .5, .75, 1):
        rng, make = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
        papers, numbers = batch(n, rng)
        found, sure = two.read(crumple(papers, strength, make))
        for a, b, p in zip(found, numbers, sure):
            right.append(a == b)
            least.append(float(p[:len(a) + 1].min()))                                      # the most uncertain digit counts
    right, least = np.array(right), np.array(least)
    print(len(right), "new labels, and", (~right).sum(), "of them are read wrong")
    for limit in (.5, .8, .9, .98):
        ok = least >= limit
        print(f"every digit at least {100 * limit:.0f} % sure: {ok.sum():5d} go through, {(ok & ~right).sum():3d} of them are wrong, {(~ok).sum():4d} go to a person")


def load():
    one, two = DigitReader(), EndToEnd()
    one.load_state_dict({k: v.float() for k, v in torch.load(OUT / "digit_reader.pt").items()})
    two.load_state_dict({k: v.float() for k, v in torch.load(OUT / "end_to_end.pt").items()})
    return one.eval(), two.eval()


def test(n=500, seed=77):
    """The same new labels for both readers, with five strengths of crumpling."""
    one, two = load()
    print("crumpled   cut right   digit right   PIPELINE   END TO END     (new labels, all digits must be right)")
    for strength in (0, .25, .5, .75, 1):
        rng, make = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
        papers, numbers = batch(n, rng)
        papers = crumple(papers, strength, make)
        cut_ok = digits_ok = digits = right1 = 0
        with torch.inference_mode():
            for p, s in zip(papers[:, 0].numpy(), numbers):
                found, boxes = pipeline(one, p)
                right1 += found == s
                if len(boxes) == len(s):
                    cut_ok, digits, digits_ok = cut_ok + 1, digits + len(s), digits_ok + sum(a == b for a, b in zip(found, s))
        right2 = sum(a == b for a, b in zip(two.read(papers)[0], numbers))
        print(f"{strength:8.2f} {100 * cut_ok / n:9.1f} % {100 * digits_ok / max(1, digits):10.1f} % {100 * right1 / n:9.1f} % {100 * right2 / n:9.1f} %", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 5000)
    how_sure() if sys.argv[1:] == ["sure"] else test()
