"""Federated learning: the pictures stay in the hospital, and the model travels.

Four hospitals of different size (we have split the patients of the NIH data into four groups). In every round, each
hospital trains the model for a while with its own patients, and sends back only the numbers of the model.
In the middle, we take the average. A big hospital counts more.

How to run it:   python federated.py                about 1 minute
What you should see: every hospital alone, all of them together, and all pictures in one place for comparison.
"""
import os

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
data = np.load(os.path.join(HERE, "..", "data", "eye_numbers.npz"))
x, y = torch.from_numpy(data["xrays"]).float(), torch.from_numpy(data["xrays_answers"]).float()
patient, train = data["xrays_patient"], data["xrays_train"]
x = (x - x[train].mean(0)) / (x[train].std(0) + 1e-6)
ROUNDS, STEPS, SHARES = 30, 20, [0.04, 0.10, 0.26, 0.60]


def auc(score, sick):
    """How often does a sick patient get a higher number than a healthy one?"""
    rank = np.argsort(np.argsort(score)) + 1
    n = sick.sum()
    return (rank[sick].sum() - n * (n + 1) / 2) / (n * (~sick).sum())


def test(model):
    """The average AUC of the three questions, for patients that no hospital has seen."""
    score, sick = model(x[~train]).detach().numpy(), y[~train].numpy() > 0
    return np.mean([auc(score[:, j], sick[:, j]) for j in range(3)])


def train_at(model, pictures, steps, dice):
    """One hospital trains the model with its own pictures."""
    step = torch.optim.SGD(model.parameters(), 0.01, weight_decay=0.03)
    for _ in range(steps):
        some = pictures[torch.randint(len(pictures), (32,), generator=dice)]
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[some]), y[some])
        step.zero_grad()
        loss.backward()
        step.step()
    return model


def copy_of(numbers):
    """A model with the same numbers."""
    model = nn.Linear(768, 3)
    model.load_state_dict(numbers)
    return model


rng, dice = np.random.default_rng(0), torch.Generator().manual_seed(0)
torch.manual_seed(0)
people = rng.permutation(np.unique(patient[train]))
groups = np.split(people, (np.cumsum(SHARES)[:-1] * len(people)).astype(int))
hospitals = [torch.from_numpy(np.where(train & np.isin(patient, g))[0]) for g in groups]
size = [len(h) for h in hospitals]
start = nn.Linear(768, 3).state_dict()

for i, h in enumerate(hospitals):
    print(f"hospital {i + 1}, alone, {len(h):5,} pictures: AUC {test(train_at(copy_of(start), h, ROUNDS * STEPS, dice)):.2f}", flush=True)

shared = start
for _ in range(ROUNDS):
    back = [train_at(copy_of(shared), h, STEPS, dice).state_dict() for h in hospitals]              # the model travels
    shared = {k: sum(n * b[k] for n, b in zip(size, back)) / sum(size) for k in start}              # the average
print(f"together, no picture leaves its house: AUC {test(copy_of(shared)):.2f}", flush=True)

everything = torch.from_numpy(np.where(train)[0])
print(f"all pictures in one place:             AUC {test(train_at(copy_of(start), everything, ROUNDS * STEPS, dice)):.2f}")
