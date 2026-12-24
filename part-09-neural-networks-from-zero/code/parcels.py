"""The closing example: a warehouse reads handwritten postcodes and sorts the parcels.

What it does : writes five test digits on each of 2,000 parcels, lets the network 784-128-10 read them, and sends a parcel
               to a person if the network is not sure. Then it moves every digit a little to the side
What it needs: numpy, torch and torchvision. Run mnist_mlp.py first
What to expect: about nine of ten postcodes are read correctly. With the rule "not sure, ask a person" almost all of the
               automatic ones are right. But if the digits move by four pixels, the network reads only about one in three
Run          : python code/parcels.py
"""
import numpy as np
import torch

from load_mnist import DATA, load
from mnist_mlp import model

model.load_state_dict(torch.load(DATA / "mnist_mlp.pt"))
x, y = [torch.from_numpy(v) for v in load(train=False)]
with torch.no_grad():
    p = torch.softmax(model(x), dim=1)
sure, says = p.max(dim=1)

if __name__ == "__main__":
    # --- 1. 2,000 parcels with five digits each ----------------------------------------------------------------------------
    codes = np.random.default_rng(0).integers(0, 10000, (2000, 5))
    right = (says == y).numpy()[codes].all(axis=1)
    print(f"one digit: right for {100 * (says == y).float().mean():.1f} %   five digits in a row: {100 * right.mean():.1f} %")

    # --- 2. Not sure? Ask a person ----------------------------------------------------------------------------------------------
    for limit in (0.5, 0.9, 0.99):
        auto = (sure.numpy()[codes] > limit).all(axis=1)
        print(f"every digit at least {100 * limit:.0f} % sure: {100 * auto.mean():.0f} % of the parcels go alone,"
              f" and {100 * right[auto].mean():.1f} % of them are right")

    # --- 3. What happens if the digits are not in the middle? ----------------------------------------------------------------------
    pictures = x.reshape(-1, 28, 28)
    for move in (0, 1, 2, 3, 4, 6):
        with torch.no_grad():
            moved = torch.roll(pictures, move, dims=2).reshape(-1, 784)
            print(f"moved by {move} pixels: right for {100 * (model(moved).argmax(1) == y).float().mean():.1f} %")
