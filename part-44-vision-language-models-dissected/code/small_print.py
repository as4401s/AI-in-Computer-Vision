"""How small can print be, so that a vision-language model still reads it? Random numbers on a label, ten for every size.

What it needs:   torch, transformers, pillow, numpy (see grounded_vqa.py)
How to run it:   python small_print.py
What to expect:  one line for every height of the digits, in pixels, and how many of the ten numbers are right
"""
import re
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from grounded_vqa import NAME, ask, load


def label(number, height, rng):
    """A picture with 640 x 480 pixels: a card box, and on it a white label. The digits are `height` pixels high."""
    paper = Image.new("RGB", (640, 480), (248, 247, 243))                    # first a big label, then we make it smaller
    pen = ImageDraw.Draw(paper)
    font = lambda size: ImageFont.load_default(size)
    pen.rectangle((14, 14, 626, 466), outline=(17, 17, 17), width=6)
    pen.text((40, 40), "TO  Winston Cat, 7 Mouse Street", font=font(34), fill=(17, 17, 17))
    pen.text((320, 215), number, font=font(200), fill=(17, 17, 17), anchor="mm")
    for x in range(44, 580, 14):                                              # the bars
        pen.rectangle((x, 340, x + int(rng.integers(3, 10)), 440), fill=(17, 17, 17))
    box = pen.textbbox((320, 215), number, font=font(200), anchor="mm")
    scale = height / (box[3] - box[1])
    paper = paper.resize((max(2, round(640 * scale)), max(2, round(480 * scale))), Image.LANCZOS)
    card = np.array([178, 132, 84]) + rng.normal(0, 5, (480, 640, 1)) + rng.normal(0, 4, (480, 1, 1))
    picture = Image.fromarray(np.clip(card, 0, 255).astype(np.uint8))
    picture.paste(paper, ((640 - paper.width) // 2, (480 - paper.height) // 2))
    return picture


if __name__ == "__main__":
    model, processor = load(sys.argv[1] if len(sys.argv) > 1 else NAME)
    rng = np.random.default_rng(0)
    for height in (60, 40, 28, 20, 14, 10, 8, 6, 5):
        right, said = 0, []
        for _ in range(10):
            number = "".join(str(d) for d in rng.integers(0, 10, 4))
            answer = ask(model, processor, label(number, height, rng), "Which number with four digits is on the label? Answer with the number only.", 12)
            answer = re.sub(r"\D", "", answer)
            right += answer == number
            said.append(f"{number}>{answer}")
        print(f"digits {height:3d} pixels high   {right:2d} of 10 right   {' '.join(said)}", flush=True)
