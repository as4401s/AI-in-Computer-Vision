"""
Rough weather for the X-ray network: what if the pictures aren't perfect?   (Video 55)

What it does:  takes the test pictures that train_hearts.py has left out, makes them grainy, and counts again: how many of the
               enlarged hearts are still found? Then it does the same with the repaired network, which has practised with such pictures.
What it needs: first run train_hearts.py two times (without and with the word rough). Then the same folder with the X-rays.
Run:           python test_hearts.py FOLDER
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

from train_hearts import HERE, SIZE, answers, network

FALSE_ALARMS = .15


def load(name):
    net = network()
    w = torch.load(f"{HERE}/../data/hearts{name}.pt")
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in w.items()})
    return net.eval()


def main(folder):
    for name, what in (("", "the first network"), ("_rough", "the repaired network")):
        net, t = load(name), pd.read_csv(f"{HERE}/../data/answers{name}.csv")
        other, test = t[t["part"] == "limit"], t[t["part"] == "test"]
        limit = other.loc[other["truth"] == 0, "answer"].quantile(1 - FALSE_ALARMS)
        files = [os.path.join(folder, f[:-4] + ".jpg") for f in test["Image Index"]]
        x = np.stack([np.asarray(Image.open(f).resize((SIZE + 16, SIZE + 16), Image.BILINEAR)) for f in files]).astype(np.float32)
        ill, rng = test["truth"].values == 1, np.random.default_rng(0)
        for grain in (0, 10, 20):                               # how far the grey levels jump, out of 255
            rough = x + rng.normal(0, grain, x.shape) if grain else x
            rough = np.clip(rough, 0, 255).round().astype(np.uint8)
            a = answers(net, torch.from_numpy(rough)) > limit
            print(f"{what:22s} grain {grain:2d}: {a[ill].mean():4.0%} of the enlarged hearts found, {a[~ill].mean():4.0%} false alarms")


if __name__ == "__main__":
    main(sys.argv[1])
