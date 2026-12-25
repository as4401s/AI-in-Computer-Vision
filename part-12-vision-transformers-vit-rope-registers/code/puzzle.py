"""The puzzle test: does a Vision Transformer notice that somebody has mixed all the patches?

What it does : asks the trained network of vit.py four times: patches in order or mixed, with and without the position embedding.
               Then it compares the position numbers of one seat with those of all other seats
What it needs: torch, timm, torchvision, opencv-python
Run          : python code/puzzle.py
"""
import torch
from torchvision.models import ViT_B_16_Weights

from vit import photo, trained

if __name__ == "__main__":
    model, x = trained(), photo()
    names = ViT_B_16_Weights.IMAGENET1K_V1.meta["categories"]
    order = torch.randperm(196, generator=torch.Generator().manual_seed(0))
    for positions in (True, False):
        with torch.no_grad():
            tidy = model(x, positions=positions)[0]
            mixed = model(x, order=order, positions=positions)[0]
        print("with positions" if positions else "without positions")
        for text, scores in (("in order", tidy), ("mixed", mixed)):
            p = scores.softmax(dim=0)
            print(f"  patches {text:9s} {names[p.argmax()]:20s} {100 * p.max():.1f} %")
        print(f"  largest difference of the 1,000 scores: {(tidy - mixed).abs().max():.6f}")

    seats = model.pos_embed[0, 1:].detach()                 # 196 seats, 768 numbers each
    seats = torch.nn.functional.normalize(seats - seats.mean(dim=0), dim=1)
    like = (seats @ seats.T).view(14, 14, 14, 14)
    r = 7
    print(f"seat in row {r}, column {r}, compared with (cosine):")
    print(f"  the next seat {like[r, r, r, r + 1]:.2f}   same row, far away {like[r, r, r, 0]:.2f}   same column, far away {like[r, r, 0, r]:.2f}   the corner {like[r, r, 0, 0]:.2f}")
