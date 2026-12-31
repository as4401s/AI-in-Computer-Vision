"""The same model in another hospital: external validation.

One question: is there a pneumonia? The model learns from X-rays of children in Guangzhou, China. Then it gets new
children from the same hospital, and after that adults from the NIH hospital in the USA.
We don't need the pictures for that: the numbers of the frozen eye (DINOv2) are saved in this folder.

How to run it:   python external_test.py            about 10 seconds
What you should see: a very good AUC at home, and a much lower one in the other hospital.
"""
import os

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
data = np.load(os.path.join(HERE, "..", "data", "eye_numbers.npz"))


def auc(score, sick):
    """How often does a sick patient get a higher number than a healthy one? (The rank formula, for all pairs.)"""
    rank = np.argsort(np.argsort(score)) + 1
    n = sick.sum()
    return (rank[sick].sum() - n * (n + 1) / 2) / (n * (~sick).sum())


def learn(x, y, steps=600, weight_decay=1e-2):
    """One layer on top of the frozen eye."""
    torch.manual_seed(0)
    model = nn.Linear(768, 1)
    step = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=weight_decay)
    balance = (1 - y).sum() / y.sum()               # there are more pictures of one kind than of the other
    for _ in range(steps):
        some = torch.randint(len(x), (64,))
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[some])[:, 0], y[some], pos_weight=balance)
        step.zero_grad()
        loss.backward()
        step.step()
    return lambda z: model(z)[:, 0].detach().numpy()


children, sick_child = torch.from_numpy(data["children"]).float(), torch.from_numpy(data["children_sick"])
train = torch.from_numpy(data["children_train"])
where = data["adults_index"]                        # adults of the NIH hospital: with pneumonia, or without any finding
adults, sick_adult = torch.from_numpy(data["xrays"][where]).float(), torch.from_numpy(data["adults_sick"])
mean, spread = children[train].mean(0), children[train].std(0) + 1e-6

model = learn((children[train] - mean) / spread, sick_child[train].float())
at_home = auc(model((children[~train] - mean) / spread), sick_child[~train].numpy())
abroad = auc(model((adults - mean) / spread), sick_adult.numpy())
print(f"learned from {int(train.sum()):,} X-rays of children")
print(f"at home, {int((~train).sum())} new children:      AUC {at_home:.2f}")
print(f"in the other hospital, {len(adults):,} adults: AUC {abroad:.2f}   (a coin gets 0.50)")

train = torch.from_numpy(data["xrays_train"][where])  # and a model that has learned in the other hospital
mean, spread = adults[train].mean(0), adults[train].std(0) + 1e-6
local = learn((adults[train] - mean) / spread, sick_adult[train].float(), steps=400, weight_decay=0.1)
print(f"a model that has learned there:       AUC {auc(local((adults[~train] - mean) / spread), sick_adult[~train].numpy()):.2f}")
