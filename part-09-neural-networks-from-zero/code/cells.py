"""A small network in medicine: 30 measurements of cell nuclei, one question.

What it does : 569 real samples from a hospital, each with 30 numbers such as size and shape of the cell nuclei. The network
               learns whether a sample is benign (harmless) or malignant (cancer)
What it needs: numpy, scikit-learn and torch
What to expect: about 97 percent right. But look at the mistakes: a missed cancer is worse than a false alarm
Run          : python code/cells.py
"""
import numpy as np
import torch
from sklearn.datasets import load_breast_cancer
from torch import nn

d = load_breast_cancer()
rng = np.random.default_rng(0).permutation(len(d.data))
train, val, test = rng[:341], rng[341:455], rng[455:]
mean, spread = d.data[train].mean(0), d.data[train].std(0)            # calculated only from the training part
x = torch.tensor((d.data - mean) / spread, dtype=torch.float32)
y = torch.tensor(1 - d.target)                                       # 1 = malignant

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(30, 16), nn.ReLU(), nn.Linear(16, 2))
optimiser = torch.optim.Adam(model.parameters(), lr=0.01)
print("samples:", len(train), len(val), len(test), " weights:", sum(p.numel() for p in model.parameters()))
best, keep = 9.0, None
for epoch in range(200):
    loss = nn.functional.cross_entropy(model(x[train]), y[train])
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    with torch.no_grad():
        v = nn.functional.cross_entropy(model(x[val]), y[val]).item()
    if v < best:                                                      # early stopping: keep the best network so far
        best, best_epoch, keep = v, epoch + 1, {k: t.clone() for k, t in model.state_dict().items()}
model.load_state_dict(keep)
print("best epoch on the validation part:", best_epoch)

with torch.no_grad():
    p = torch.softmax(model(x[test]), dim=1)[:, 1].numpy()
truth = y[test].numpy()
for limit in (0.5, 0.1):
    says = p > limit
    print(f"limit {limit}: right {100 * np.mean(says == truth):.1f} %,  cancers found {int((says & (truth == 1)).sum())} of {int(truth.sum())},"
          f"  false alarms {int((says & (truth == 0)).sum())}")
