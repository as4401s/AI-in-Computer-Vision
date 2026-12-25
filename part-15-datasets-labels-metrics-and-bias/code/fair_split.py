"""Split by patient, not by picture.

What it does : 1. a fair split in four lines, and the check that no patient is in both piles
               2. how large is the lie? Tissue photos from ten slides, once split by photo and once split by slide
What it needs: numpy, torch. For the second part the file tissue_tokens.npz of video 12. Run code/tissue.py of part 12 first
Run          : python code/fair_split.py
"""
from pathlib import Path

import numpy as np

TOKENS = Path(__file__).resolve().parents[2] / "part-12-vision-transformers-vit-rope-registers" / "data" / "tissue_tokens.npz"


def split(patient, share=0.2, seed=0):
    """True for every photo that belongs to the test."""
    names = np.random.RandomState(seed).permutation(np.unique(patient))
    chosen = names[:int(share * len(names))]
    test = np.isin(patient, chosen)
    assert not set(patient[test]) & set(patient[~test])         # no patient may be in both piles
    return test


def learn(x, y):
    """One layer on top of the finished tokens, like in video 12."""
    import torch
    torch.manual_seed(0)
    x, y = torch.nn.functional.normalize(torch.from_numpy(x), dim=1), torch.from_numpy(y)
    mean, spread = x.mean(dim=0), x.std(dim=0) + 1e-6
    layer = torch.nn.Linear(x.shape[1], int(y.max()) + 1)
    step = torch.optim.AdamW(layer.parameters(), 1e-3, weight_decay=0.1)
    for _ in range(60):
        for i in torch.randperm(len(x)).split(128):
            step.zero_grad()
            torch.nn.functional.cross_entropy(layer((x[i] - mean) / spread), y[i]).backward()
            step.step()
    return lambda z: layer((torch.nn.functional.normalize(torch.from_numpy(z), dim=1) - mean) / spread).argmax(dim=1).numpy()


if __name__ == "__main__":
    patient = np.array([1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 5, 5])    # 12 photos of 5 patients
    test = split(patient)
    print("patient of every photo:", patient)
    print("in the test?           ", test.astype(int))
    if TOKENS.exists():
        d = np.load(TOKENS)
        x, y, slide = d["x"], d["y"], d["slide"]
        by_photo = np.random.RandomState(0).permutation(len(y)) % 10
        for name, pile in (("split by photo", by_photo), ("split by slide", slide - 1)):
            good = np.zeros(len(y), bool)
            for k in range(10):
                good[pile == k] = learn(x[pile != k], y[pile != k])(x[pile == k]) == y[pile == k]
            print(f"{name}: right for {100 * good.mean():.1f} % of {len(y):,} photos", flush=True)
