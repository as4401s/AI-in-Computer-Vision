"""Train the small network of Video 1, and watch it take a shortcut.

What it does : teaches SmallNet to read handwritten digits on coloured paper, 8,000 to learn from, 2,000 to test
What it needs: PyTorch and NumPy. An ordinary laptop is enough, it takes a few minutes.
What to expect: about 97 percent right answers on digits that the network has never seen
Run          : python code/train_small_network.py                 # paper in random colours
               python code/train_small_network.py --shortcut      # every digit gets its own paper colour
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from networks import SmallNet

DATA = Path(__file__).resolve().parent.parent / "data" / "digits.npz"
LEARN = 8000                                              # the first 8,000 digits are for learning, the rest for testing
INK = np.array([.08, .09, .13], np.float32)[None, :, None, None]


def hsv(hue, strength, bright):
    """Turn hue, strength and brightness into red, green and blue."""
    i = (hue * 6).astype(int) % 6
    f = hue * 6 - np.floor(hue * 6)
    p, q, t = bright * (1 - strength), bright * (1 - strength * f), bright * (1 - strength * (1 - f))
    red = np.choose(i, [bright, q, p, p, t, bright])
    green = np.choose(i, [t, bright, bright, q, p, p])
    blue = np.choose(i, [p, p, t, bright, bright, q])
    return np.stack([red, green, blue], 1)


def paper(n, rng, digits=None):
    """Colour of the paper: a random light colour, or one fixed colour for every digit."""
    if digits is None:
        return hsv(rng.rand(n), rng.uniform(.05, .45, n), np.full(n, .93))
    return hsv(digits / 10.0, np.full(n, .45), np.full(n, .93))


def labels(digits, colours, rng, light=(.75, 1.05), noise=.03, shift=2):
    """Write the digits on coloured paper: 32 by 32 pixels, a little moved, a little brighter or darker."""
    n = len(digits)
    big = np.zeros((n, 32, 32), np.float32)
    for i in range(n):
        dy, dx = rng.randint(-shift, shift + 1, 2) if shift else (0, 0)
        y, x = 2 + dy, 2 + dx
        y0, x0, y1, x1 = max(y, 0), max(x, 0), min(y + 28, 32), min(x + 28, 32)
        big[i, y0:y1, x0:x1] = digits[i, y0 - y:y1 - y, x0 - x:x1 - x]
    picture = colours[:, :, None, None] * (1 - big[:, None]) + INK * big[:, None]
    picture = picture * rng.uniform(*light, (n, 1, 1, 1)) + rng.normal(0, noise, (n, 3, 32, 32))
    return torch.tensor((np.clip(picture, 0, 1).astype(np.float32) - .5) / .5)


def right(net, pictures, answers):
    """Share of right answers."""
    with torch.no_grad():
        guess = torch.cat([net(pictures[i:i + 500]) for i in range(0, len(pictures), 500)]).argmax(1)
    return (guess == answers).float().mean().item()


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--shortcut", action="store_true", help="every digit gets its own paper colour")
    options.add_argument("--rounds", type=int, default=12)
    args = options.parse_args()
    torch.manual_seed(7)

    file = np.load(DATA)
    x, y = file["images"].astype(np.float32) / 255, file["labels"].astype(int)
    learn_x, learn_y, test_x, test_y = x[:LEARN], y[:LEARN], x[LEARN:], y[LEARN:]
    answers = torch.tensor(test_y)

    # three tests with new digits: paper as in the lessons, random paper, and paper in the colour of another digit
    r = np.random.RandomState(5)
    same = labels(test_x, paper(len(test_x), r, test_y if args.shortcut else None), r)
    r = np.random.RandomState(6)
    other = labels(test_x, paper(len(test_x), r, (test_y + r.randint(1, 10, len(test_y))) % 10), r)

    net = SmallNet()
    best = torch.optim.Adam(net.parameters(), 2e-3)       # moves every parameter a small step at a time
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(best, args.rounds * LEARN // 64 + 1)
    rng = np.random.RandomState(1)
    print(f"before the first lesson: {right(net, same, answers):.1%}")
    for lesson in range(1, args.rounds + 1):
        order = rng.permutation(LEARN)
        pictures = labels(learn_x[order], paper(LEARN, rng, learn_y[order] if args.shortcut else None), rng)
        truth = torch.tensor(learn_y[order])
        for i in range(0, LEARN, 64):                     # 64 pictures at a time
            loss = F.cross_entropy(net(pictures[i:i + 64]), truth[i:i + 64])    # how wrong are the answers?
            best.zero_grad(); loss.backward(); best.step(); slower.step()       # move all parameters a tiny step
        print(f"round {lesson:2d}: {right(net, same, answers):.1%} right on new digits")
    if args.shortcut:
        print(f"digits on paper in another colour: {right(net, other, answers):.1%}")
        blank = labels(np.zeros((10, 28, 28), np.float32), paper(10, rng, np.arange(10)), rng, (1, 1), 0, 0)
        sure = net(blank).softmax(1).max(1)
        print("empty labels, one per colour, the network says:", sure.indices.tolist())
        print("and it is this sure:", [f"{v:.1%}" for v in sure.values.tolist()])
    else:
        for light in (1.0, .5, .35):
            r = np.random.RandomState(9)
            dark = labels(test_x, paper(len(test_x), np.random.RandomState(8)), r, (light, light + .001))
            print(f"light at {light:.0%}: {right(net, dark, answers):.1%}")


if __name__ == "__main__":
    main()
