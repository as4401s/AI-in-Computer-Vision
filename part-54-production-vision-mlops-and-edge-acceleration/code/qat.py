"""
Practise with the small suitcase: quantisation-aware training   (Video 54)

What it does:  a very small network learns to read handwritten digits. Then we store its weights and values with fewer and fewer bits.
               First, only afterwards. And then the better way: during the training, the network already feels the rounding.
               The trick is called straight-through estimator: forwards we round, backwards we pretend that we didn't.
What it needs: torch, numpy, scikit-learn (the 1,797 digits come with it, UCI, CC BY 4.0).
Run:           python qat.py
What you see:  for 8, 4, 3 and 2 bits: how many digits are right, rounded afterwards, and with practice. About one minute.
"""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.datasets import load_digits


def rounded(x, bits, low, high):
    """Only 2^bits steps between low and high. Backwards, the rounding is invisible (straight-through estimator)."""
    step = (high - low) / (2 ** bits - 1)
    y = torch.round((x.clamp(low, high) - low) / step) * step + low
    return x + (y - x).detach()


class Reader(torch.nn.Module):
    """Two small convolutions and one list of ten answers."""
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = torch.nn.Conv2d(1, 12, 3, padding=1), torch.nn.Conv2d(12, 24, 3, stride=2, padding=1), torch.nn.Linear(24 * 16, 10)
        self.bits, self.top = 0, [1., 1., 1.]                   # 0 bits means: no rounding

    def layer(self, i, layer, x, how):
        w = layer.weight
        if self.bits:
            w = rounded(w, self.bits, *(float(v) for v in (w.detach().min(), w.detach().max())))
            x = rounded(x, self.bits, 0., self.top[i])
        else:
            self.top[i] = max(self.top[i] * .99, float(x.detach().max()))       # calibration: the biggest value that comes in
        return how(x, w, layer.bias)

    def forward(self, x):
        x = F.relu(self.layer(0, self.a, x, lambda x, w, b: F.conv2d(x, w, b, padding=1)))
        x = F.relu(self.layer(1, self.b, x, lambda x, w, b: F.conv2d(x, w, b, stride=2, padding=1)))
        return self.layer(2, self.c, x.flatten(1), F.linear)


def train(net, x, y, rounds, rate):
    maker = torch.optim.Adam(net.parameters(), rate)
    for r in range(rounds):
        for part in torch.randperm(len(x)).split(64):
            loss = F.cross_entropy(net(x[part]), y[part])
            maker.zero_grad()
            loss.backward()
            maker.step()


def right(net, x, y):
    with torch.no_grad():
        return (net(x).argmax(1) == y).float().mean().item() * 100


def main():
    d = load_digits()
    x, y = torch.tensor(d.images[:, None] / 16, dtype=torch.float32), torch.tensor(d.target)
    order = torch.from_numpy(np.random.default_rng(0).permutation(len(x)))
    learn, test = order[:1200], order[1200:]
    table = {b: [] for b in (0, 8, 4, 3, 2)}
    for seed in range(5):
        torch.manual_seed(seed)
        net = Reader()
        train(net, x[learn], y[learn], 30, 3e-3)
        table[0].append((right(net, x[test], y[test]),) * 2)
        start = {k: v.clone() for k, v in net.state_dict().items()}
        for bits in (8, 4, 3, 2):
            net.load_state_dict(start)
            net.bits = bits
            after = right(net, x[test], y[test])
            train(net, x[learn], y[learn], 15, 1e-3)
            table[bits].append((after, right(net, x[test], y[test])))
            net.bits = 0
    print(f"{len(test)} test digits, the average of five networks")
    for bits, rows in table.items():
        a, b = np.mean(rows, 0)
        print(f"{bits or 32:3d} bits: {a:5.1f} % right" + ("" if not bits else f", and with practice {b:5.1f} %"))


if __name__ == "__main__":
    main()
