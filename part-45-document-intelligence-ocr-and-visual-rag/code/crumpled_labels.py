"""Shipping labels that nobody has to collect: we draw them, and then we crumple them.

What it does:    draws box numbers on paper, bends the paper with random folds, and puts light on it, so that folds get dark sides.
What it needs:   numpy, pillow, torch
How to run it:   python crumpled_labels.py          (saves labels.png: every row is crumpled more than the one above)
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HIGH, WIDE = 48, 192        # the size of a label in pixels
LONGEST = 7                 # a box number has four to seven digits


def clean(number, rng):
    """Black digits on white paper, in a random size, a random thickness and a random place."""
    paper = Image.new("L", (WIDE, HIGH), 255)
    font = ImageFont.load_default(size=int(rng.integers(26, 37)))
    bold = int(rng.integers(0, 2))
    pen = ImageDraw.Draw(paper)
    left, top, right, bottom = pen.textbbox((0, 0), number, font=font, stroke_width=bold)
    x = rng.integers(6, max(7, WIDE - 6 - (right - left))) - left
    y = rng.integers(5, max(6, HIGH - 5 - (bottom - top))) - top
    pen.text((x, y), number, fill=int(rng.integers(0, 60)), font=font, stroke_width=bold)
    return np.asarray(paper, np.float32) / 255


def batch(n, rng):
    """n clean labels and their numbers."""
    numbers = ["".join(rng.choice(list("0123456789"), rng.integers(4, LONGEST + 1))) for _ in range(n)]
    return torch.from_numpy(np.stack([clean(s, rng) for s in numbers]))[:, None], numbers


def crumple(paper, strength, make=None):
    """Bend the paper. strength 0 is flat, and 1 is a label from the bottom of a very full truck.

    Every fold is a soft step in the height of the paper. The slope moves the ink sideways, and it also makes light and shadow."""
    n = len(paper)
    y, x = torch.meshgrid(torch.linspace(-1, 1, HIGH), torch.linspace(-4, 4, WIDE), indexing="ij")
    slope_x, slope_y = torch.zeros(n, HIGH, WIDE), torch.zeros(n, HIGH, WIDE)
    for _ in range(9):
        r = torch.rand(n, 4, 1, 1, generator=make)
        angle, place, width, size = r[:, 0] * 3.1416, r[:, 1] * 8 - 4, .06 + .22 * r[:, 2], r[:, 3] * 2 - 1
        d = (x * torch.cos(angle) + y * torch.sin(angle) - place * torch.cos(angle)) / width   # how far is this pixel from the fold?
        bend = size * torch.exp(-d ** 2)
        slope_x, slope_y = slope_x + bend * torch.cos(angle), slope_y + bend * torch.sin(angle)
    s = torch.as_tensor(strength, dtype=torch.float32).view(-1, 1, 1)
    grid = torch.stack([(x + .30 * s * slope_x) / 4, y + .42 * s * slope_y], -1).expand(n, HIGH, WIDE, 2)
    bent = F.grid_sample(paper, grid, padding_mode="border", align_corners=True)
    light = (1 - .16 * s - .55 * s * (.8 * slope_x + .6 * slope_y)).clamp(.18, 1.15)[:, None]
    noise = torch.randn(bent.shape, generator=make) * .03
    return (bent * light * .86 + noise).clamp(0, 1)


if __name__ == "__main__":
    rng, make = np.random.default_rng(3), torch.Generator().manual_seed(3)
    papers, numbers = batch(5, rng)
    rows = [torch.cat(list(crumple(papers, s, make)[:, 0]), 1) for s in (0, .25, .5, .75, 1)]
    picture = Image.fromarray((torch.cat(rows, 0).numpy() * 255).astype(np.uint8))
    picture.save("labels.png")
    print("numbers:", numbers, "  saved labels.png", picture.size)
