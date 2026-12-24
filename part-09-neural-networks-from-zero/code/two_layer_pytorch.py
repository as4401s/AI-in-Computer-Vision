"""The same network with two layers, now in PyTorch. Same data, same start, same steps, so the same numbers come out.

What it does : repeats two_layer_numpy.py. We write no backpropagation, because loss.backward() does it for us
What it needs: numpy, scikit-learn and torch
What to expect: the same loss and the same result as the numpy version
Run          : python code/two_layer_pytorch.py
"""
import numpy as np
import torch
from torch import nn

from two_layer_numpy import START, batch, rate, x_test, x_train, y_test, y_train

x, y, x_new, y_new = [torch.from_numpy(v) for v in (x_train, y_train, x_test, y_test)]

model = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10)).double()
with torch.no_grad():                                              # copy the start numbers of the numpy version
    for layer, W, b in ((model[0], START[0], START[1]), (model[2], START[2], START[3])):
        layer.weight.copy_(torch.from_numpy(W.T))
        layer.bias.copy_(torch.from_numpy(b))

loss_function = nn.CrossEntropyLoss()
optimiser = torch.optim.SGD(model.parameters(), lr=rate)
print("weights:", sum(p.numel() for p in model.parameters()))

order = np.random.default_rng(1)
for epoch in range(1, 31):
    mixed = order.permutation(len(x))
    for i in range(0, len(x), batch):
        pick = mixed[i: i + batch]
        loss = loss_function(model(x[pick]), y[pick])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    if epoch in (1, 2, 5, 10, 30):
        with torch.no_grad():
            right = (model(x_new).argmax(dim=1) == y_new).double().mean()
            print(f"epoch {epoch:2d}   loss {loss_function(model(x), y):.3f}  right for new digits {100 * right:.1f} %")
