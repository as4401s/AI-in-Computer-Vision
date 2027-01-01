"""Is the box open? Has the robot taken two things? A small layer on top of a frozen eye.

The eye is DINOv2-small. It is not trained any more. For every picture it gives one list of numbers for the whole picture and
one for every small piece of it. Our small layer learns from these numbers. Every product was photographed by four cameras,
and the worst of the four answers counts: if one camera sees that the box is open, the box is open.

How to run it:
    python damage_check.py                       shows the result of the video again, from the saved scores
    python damage_check.py train FOLDER          calculates everything new. FOLDER holds the pictures (made smaller to 612 x 512)
                                                 and labels.json of ARMBench, see ../data/README.md
What you should see: with 5 false alarms for 100 good ones, it finds about 80 of 100 open or broken ones, and 37 of 100 double ones.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SAVED = os.path.join(HERE, "..", "data", "damage_scores.npz")
KINDS = ["package_defect", "multi_pick"]              # open or broken, and two things at once


def report(scores, truth):
    """How many bad ones are found, if we allow 5 (or 1) false alarms for 100 good ones?"""
    good = truth.sum(1) == 0
    print(f"{good.sum()} good products, {truth[:, 0].sum()} open or broken, {truth[:, 1].sum()} times two things")
    for k, name in enumerate(("open or broken", "two things at once")):
        found = {alarms: [] for alarms in (.05, .01)}
        for s in scores:                               # three runs with other random numbers
            for alarms in found:
                limit = np.quantile(s[good, k], 1 - alarms)
                found[alarms].append((s[truth[:, k] > 0, k] > limit).mean())
        print(f"{name:20s} found with 5 % false alarms: {np.mean(found[.05]):.0%}   with 1 %: {np.mean(found[.01]):.0%}")


def train(folder):
    """The eye looks at every picture once. Then the small layer learns, five times with other products for the test."""
    import cv2
    import torch
    from torch import nn
    from transformers import AutoModel

    with open(os.path.join(folder, "labels.json")) as f:
        labels = json.load(f)
    names = sorted(n for n in labels if os.path.exists(os.path.join(folder, n + ".jpg")))
    eye = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    mean, std = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]
    whole, pieces = [], []
    with torch.inference_mode():
        for a in range(0, len(names), 8):
            batch = []
            for n in names[a:a + 8]:
                picture = cv2.resize(cv2.imread(os.path.join(folder, n + ".jpg")), (448, 378), interpolation=cv2.INTER_AREA)
                batch.append((torch.from_numpy(picture[..., ::-1].copy()).permute(2, 0, 1).float() / 255 - mean) / std)
            h = eye(pixel_values=torch.stack(batch)).last_hidden_state
            whole.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1))
            grid = h[:, 1:].view(len(batch), 27, 32, 384).permute(0, 3, 1, 2)
            pieces.append(nn.functional.avg_pool2d(grid, 2).flatten(2).transpose(1, 2))
    whole, pieces = nn.functional.normalize(torch.cat(whole), dim=1) * 20, torch.cat(pieces)
    pieces = (pieces - pieces.mean((0, 1))) / pieces.std((0, 1))

    product = [n.rsplit("_", 1)[0] for n in names]     # four pictures belong to one product
    products = sorted(set(product))
    number = torch.tensor([products.index(p) for p in product])
    y = torch.tensor([[labels[n]["label"] == k for k in KINDS] for n in names]).float()
    truth = torch.stack([y[number == p].amax(0) for p in range(len(products))])

    class SmallLayer(nn.Module):
        """One answer from the whole picture, plus the loudest answers of its pieces."""

        def __init__(self):
            super().__init__()
            self.whole, self.piece = nn.Linear(768, 2), nn.Linear(384, 2)
            self.sharp, self.drop = nn.Parameter(torch.tensor(1.)), nn.Dropout(.3)

        def forward(self, w, p):
            r = self.sharp.exp()
            return self.whole(self.drop(w)) + torch.logsumexp(self.piece(self.drop(p)) * r, 1) / r

    runs = []
    for seed in range(3):
        fold = torch.from_numpy(np.random.default_rng(seed).integers(0, 5, len(products)))
        scores = torch.zeros(len(products), 2)
        for k in range(5):                             # the products of this fold are never in the training
            torch.manual_seed(seed * 10 + k)
            layer = SmallLayer()
            optimizer = torch.optim.AdamW(layer.parameters(), 1e-3, weight_decay=.1)
            learn, check = (fold[number] != k).nonzero()[:, 0], (fold[number] == k).nonzero()[:, 0]
            weight = ((1 - y[learn]).sum(0) / y[learn].sum(0)).clamp(max=12)       # bad ones are rare, so they count more
            for _ in range(12):
                for b in learn[torch.randperm(len(learn))].split(64):
                    loss = nn.functional.binary_cross_entropy_with_logits(layer(whole[b], pieces[b]), y[b], pos_weight=weight)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            layer.eval()
            with torch.no_grad():
                answer = layer(whole[check], pieces[check])
            for p in number[check].unique():
                scores[p] = answer[number[check] == p].amax(0)                     # the worst of the four cameras
            here = fold == k
            good = here & (truth.sum(1) == 0)
            scores[here] = (scores[here] - scores[good].mean(0)) / scores[good].std(0)      # the same scale for all five folds
        runs.append(scores.numpy())
    return np.stack(runs), truth.numpy().astype(int)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "train":
        report(*train(sys.argv[2]))
    else:
        saved = np.load(SAVED)
        report(saved["scores"], saved["truth"])
