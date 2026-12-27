"""A very small DETR learns 120 photos by heart. How often does the matching change from one round to the next?

What it needs:   torch, torchvision, scipy, opencv-python, and ultralytics (only for the photos of COCO128)
What to expect:  one round takes 2 to 3 seconds. In the first 50 rounds about one in four objects gets a new query, after
                 300 rounds fewer than one in twenty.          python mini_detr.py 100     only 100 rounds
"""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torchvision.models import ResNet50_Weights, resnet50
from torchvision.ops import box_iou, generalized_box_iou
from detr_tools import MEAN, STD, corners

D, QUERIES, NAMES, SIDE = 128, 30, 80, 320                     # width of a token, queries, names of COCO, size of the photo


def load_photos():
    """The maps of a finished ResNet-50 for every photo with 1 to 20 objects, and the labels (name, centre, width, height)."""
    from ultralytics.data.utils import check_det_dataset
    files = sorted(Path(check_det_dataset("coco128.yaml")["train"]).glob("*.jpg"))
    net, maps, labels = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2).eval(), [], []
    front = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
    for f in files:
        text = Path(str(f).replace("images", "labels")).with_suffix(".txt")
        objects = np.loadtxt(text).reshape(-1, 5) if text.exists() else np.zeros((0, 5))
        if 1 <= len(objects) <= 20:
            image = cv2.resize(cv2.imread(str(f)), (SIDE, SIDE))[:, :, ::-1].copy()
            x = (torch.from_numpy(image).permute(2, 0, 1).float() / 255 - MEAN) / STD
            with torch.no_grad():
                maps.append(front(x[None])[0])
            labels.append(torch.tensor(objects, dtype=torch.float32))
    return torch.stack(maps), labels


def waves(box):
    """Four numbers of a box as many waves, so that a network can read small differences: [..., 4] -> [..., D]."""
    f = 10000 ** (torch.arange(D // 8) / (D // 4 / 2))
    z = box[..., None] * 2 * np.pi * 20 / f
    return torch.cat([z.sin(), z.cos()], -1).flatten(-2)


class Layer(nn.Module):
    """One decoder layer: the queries talk to each other, then they look at the photo, then every query thinks for itself."""

    def __init__(self):
        super().__init__()
        self.talk = nn.MultiheadAttention(D, 4, batch_first=True)
        self.look = nn.MultiheadAttention(D, 4, batch_first=True)
        self.think = nn.Sequential(nn.Linear(D, 256), nn.ReLU(), nn.Linear(256, D))
        self.norm = nn.ModuleList([nn.LayerNorm(D) for _ in range(3)])

    def forward(self, q, pos, tokens, token_pos):
        q = self.norm[0](q + self.talk(q + pos, q + pos, q, need_weights=False)[0])
        q = self.norm[1](q + self.look(q + pos, tokens + token_pos, tokens, need_weights=False)[0])
        return self.norm[2](q + self.think(q))


class MiniDETR(nn.Module):
    """30 queries, 3 decoder layers, about 815,000 parameters (the backbone is not trained)."""

    def __init__(self):
        super().__init__()
        self.project, self.even = nn.Conv2d(1024, D, 1), nn.GroupNorm(8, D)
        self.layers = nn.ModuleList([Layer() for _ in range(3)])
        self.start = nn.Parameter(torch.randn(QUERIES, 4))
        self.kind = nn.Embedding(NAMES + 1, D)
        self.position = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, D))
        self.name = nn.Linear(D, NAMES + 1)
        self.box = nn.Sequential(nn.Linear(D, D), nn.ReLU(), nn.Linear(D, 4))
        nn.init.zeros_(self.box[-1].weight)
        nn.init.zeros_(self.box[-1].bias)
        g = (torch.arange(20) + .5) / 20
        y, x = torch.meshgrid(g, g, indexing="ij")
        self.token_position = nn.Linear(D, D)
        self.register_buffer("grid", torch.stack([x.flatten(), y.flatten(), 0 * x.flatten(), 0 * y.flatten()], 1))

    def forward(self, maps):
        tokens = self.even(self.project(maps)).flatten(2).transpose(1, 2)
        token_pos = self.token_position(waves(self.grid))[None]
        box = self.start.sigmoid()[None].expand(len(maps), -1, -1)
        q = self.kind.weight[NAMES][None, None].expand(len(maps), QUERIES, -1)
        out = []
        for layer in self.layers:
            q = layer(q, self.position(waves(box)), tokens, token_pos)
            better = (self.box(q) + torch.logit(box.clamp(1e-4, 1 - 1e-4))).sigmoid()
            out.append((self.name(q), better))
            box = better.detach()
        return out


def match(names, boxes, objects):
    """The best plan between 30 answers and the objects of one photo."""
    cost = -names.softmax(-1)[:, objects[:, 0].long()] + 5 * torch.cdist(boxes, objects[:, 1:], p=1) \
        - 2 * generalized_box_iou(corners(boxes), corners(objects[:, 1:]))
    return linear_sum_assignment(cost.detach().numpy())


def train(maps, labels, rounds=400, seed=0):
    """Returns for every round: how many objects changed their query, and how many objects are found."""
    torch.manual_seed(seed)
    net = MiniDETR()
    optimiser = torch.optim.AdamW(net.parameters(), 2e-4, weight_decay=1e-4)
    weight = torch.ones(NAMES + 1)
    weight[NAMES] = .1                                         # "no object" counts only one tenth
    plan, history = {}, []
    for r in range(rounds):
        new_plan = {}
        for batch in torch.randperm(len(maps)).split(16):
            objects, loss = [labels[i] for i in batch], 0
            out = net(maps[batch])
            for number, (names, boxes) in enumerate(out):
                target, box_loss = torch.full((len(batch), QUERIES), NAMES), 0
                for a, obj in enumerate(objects):
                    rows, cols = match(names[a], boxes[a], obj)
                    target[a, rows] = obj[cols, 0].long()
                    b, t = boxes[a, rows], obj[cols, 1:]
                    box_loss = box_loss + 5 * (b - t).abs().sum() + 2 * (1 - generalized_box_iou(corners(b), corners(t)).diagonal()).sum()
                    if number == 2:
                        new_plan.update({(int(batch[a]), int(c)): int(q) for q, c in zip(rows, cols)})
                loss = loss + F.cross_entropy(names.flatten(0, 1), target.flatten(), weight) + box_loss / sum(map(len, objects))
            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), .1)
            optimiser.step()
        changed = np.mean([new_plan[k] != plan[k] for k in new_plan]) if plan else 1.
        plan, found = new_plan, 0
        with torch.no_grad():
            names, boxes = net(maps)[-1]
        for n, b, obj in zip(names.softmax(-1), boxes, labels):
            score, name = n[:, :-1].max(-1)
            good = (box_iou(corners(b), corners(obj[:, 1:])) > .5) & (name[:, None] == obj[:, 0].long()[None]) & (score[:, None] > .5)
            found += int(good.any(0).sum())
        history.append((changed, found / sum(map(len, labels))))
        if r < 3 or r % 10 == 9:
            print(f"round {r + 1:3d}: {changed:4.0%} of the objects got a new query, {history[-1][1]:4.0%} are found", flush=True)
    return history


if __name__ == "__main__":
    maps, labels = load_photos()
    print(len(maps), "photos with", sum(map(len, labels)), "objects")
    history = np.array(train(maps, labels, int(sys.argv[1]) if len(sys.argv) > 1 else 400))
    print(f"rounds 2 to 50: on average {history[1:50, 0].mean():.0%} of the objects change their query")
    if len(history) > 310:
        print(f"after round 300: {history[300:, 0].mean():.0%}")
