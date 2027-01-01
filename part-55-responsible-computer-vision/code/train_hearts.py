"""
A small network that looks for an enlarged heart on chest X-rays   (Video 55)

What it does:  takes ResNet-18, which has already seen a million photos, and trains it further with chest X-rays of the NIH.
               The same patient is never in the training and in the test. At the end, it writes one line per test picture into answers.csv:
               sex, age, how the picture was taken, the truth, and the answer of the network. subgroup_report.py reads this file.
What it needs: torch, torchvision, pandas, pillow, a folder with the X-rays (320 x 320, grey) and the table of the NIH (Data_Entry_2017).
Run:           python train_hearts.py FOLDER TABLE.csv SEED           (the first network)
               python train_hearts.py FOLDER TABLE.csv SEED rough     (the repaired one: it also practises with grainy, dark and bright pictures)
Takes:         about half an hour on a small computer. This is a teaching example.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
EPOCHS, BATCH, SIZE = 4, 32, 224


def load(folder, table):
    """The list of pictures we have, and the pictures themselves (as small numbers from 0 to 255)."""
    t = pd.read_csv(table)
    t["file"] = folder + "/" + t["Image Index"].str[:-4] + ".jpg"
    t = t[t["file"].map(os.path.exists)].reset_index(drop=True)
    t["truth"] = t["Finding Labels"].str.contains("Cardiomegaly").astype(int)      # the medical word for an enlarged heart
    t = t.rename(columns={"Patient Gender": "sex", "Patient Age": "age", "View Position": "view", "Patient ID": "patient"})
    x = np.stack([np.asarray(Image.open(f).resize((SIZE + 16, SIZE + 16), Image.BILINEAR)) for f in t["file"]])
    return t[["Image Index", "patient", "sex", "age", "view", "truth"]], torch.from_numpy(x)


def network():
    net = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    net.fc = torch.nn.Linear(512, 1)                            # one answer instead of 1,000
    return net


def prepare(x, move=None, rough=False):
    """Cut 224 x 224 out (in training: at a random place), and bring the numbers to about -2 to 2."""
    a, b = (8, 8) if move is None else move
    x = x[:, a:a + SIZE, b:b + SIZE].float() / 255
    if rough:                                                   # like pictures from other machines: brighter or darker, and with noise
        n = len(x)
        x = x * (.6 + .8 * torch.rand(n, 1, 1)) + torch.randn_like(x) * .1 * torch.rand(n, 1, 1)
        x = x.clamp(0, 1)
    return ((x - .5) / .25)[:, None].repeat(1, 3, 1, 1)


@torch.no_grad()
def answers(net, x):
    net.eval()
    return torch.cat([torch.sigmoid(net(prepare(x[i:i + 64])))[:, 0] for i in range(0, len(x), 64)]).numpy()


def main(folder, table, seed=0, rough=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t, x = load(folder, table)
    who = rng.permutation(t["patient"].unique())                # we deal out patients, and not pictures
    a, b = int(.6 * len(who)), int(.75 * len(who))
    part = {p: 0 for p in who[:a]} | {p: 1 for p in who[a:b]} | {p: 2 for p in who[b:]}
    part = t["patient"].map(part).values
    train = np.flatnonzero(part == 0)
    y = torch.tensor(t["truth"].values, dtype=torch.float32)
    weight = (1 - y[train].mean()) / y[train].mean()
    print("pictures: training", len(train), " choosing the limit", (part == 1).sum(), " test", (part == 2).sum(), flush=True)

    net = network()
    steps = EPOCHS * (len(train) // BATCH)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=steps, pct_start=.15)
    for epoch in range(EPOCHS):
        net.train()
        order, total = rng.permutation(train), 0
        for i in range(0, len(order) - BATCH + 1, BATCH):
            k = order[i:i + BATCH]
            loss = F.binary_cross_entropy_with_logits(net(prepare(x[k], rng.integers(0, 17, 2), rough))[:, 0], y[k], pos_weight=weight)
            opt.zero_grad(); loss.backward(); opt.step(); plan.step()
            total += loss.item() * BATCH
        print("epoch", epoch + 1, "mistake", round(total / len(order), 3), flush=True)

    name = ("_rough" if rough else "") + str(seed or "")
    t["part"] = np.array(["train", "limit", "test"])[part]
    t["answer"] = answers(net, x).round(4)
    t[t["part"] != "train"].drop(columns="patient").to_csv(f"{HERE}/../data/answers{name}.csv", index=False)
    torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, f"{HERE}/../data/hearts{name}.pt")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0, "rough" in sys.argv)
