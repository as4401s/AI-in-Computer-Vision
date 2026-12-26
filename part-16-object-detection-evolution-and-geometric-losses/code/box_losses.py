"""Five ways to say how wrong a box is: L1, IoU, GIoU, DIoU and CIoU.

What it does:    1. the IoU family in NumPy and in PyTorch, compared with torchvision
                 2. a race: every loss pulls the same wrong boxes to the right place, step by step
What it needs:   numpy, torch, torchvision
What to expect:  a table of the race after less than one minute
Boxes are written as [left, top, right, bottom].
"""
import math
import numpy as np
import torch


# ---------------------------------------------------------------- 1. NumPy, for two boxes
def box_scores(a, b):
    """IoU, GIoU, DIoU and CIoU of two boxes."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))                   # shared width
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))                   # shared height
    wa, ha, wb, hb = a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1]
    union = wa * ha + wb * hb - w * h
    iou = w * h / union
    cw = max(a[2], b[2]) - min(a[0], b[0])                          # the smallest frame around both boxes
    ch = max(a[3], b[3]) - min(a[1], b[1])
    giou = iou - (cw * ch - union) / (cw * ch)                      # minus the empty part of the frame
    d2 = ((a[0] + a[2] - b[0] - b[2]) / 2) ** 2 + ((a[1] + a[3] - b[1] - b[3]) / 2) ** 2
    diou = iou - d2 / (cw ** 2 + ch ** 2)                           # minus the distance of the centres
    v = 4 / math.pi ** 2 * (math.atan(wb / hb) - math.atan(wa / ha)) ** 2
    alpha = v / (1 - iou + v) if v > 0 else 0
    return iou, giou, diou, diou - alpha * v                        # minus the difference of the shapes


# ---------------------------------------------------------------- 2. PyTorch, for many boxes at once
def box_loss(kind, a, b):
    """The loss of every box in a against the box in b. Both have the shape [number, 4]."""
    if kind == "L1":
        return (a - b).abs().sum(-1)
    wh = (torch.minimum(a[:, 2:], b[:, 2:]) - torch.maximum(a[:, :2], b[:, :2])).clamp(min=0)
    wa, wb = (a[:, 2:] - a[:, :2]).clamp(min=1e-7), (b[:, 2:] - b[:, :2]).clamp(min=1e-7)
    shared = wh.prod(-1)
    union = wa.prod(-1) + wb.prod(-1) - shared
    iou = shared / union
    if kind == "IoU":
        return 1 - iou
    frame = torch.maximum(a[:, 2:], b[:, 2:]) - torch.minimum(a[:, :2], b[:, :2])
    if kind == "GIoU":
        return 1 - iou + (frame.prod(-1) - union) / frame.prod(-1)
    centres = ((a[:, :2] + a[:, 2:] - b[:, :2] - b[:, 2:]) / 2).pow(2).sum(-1) / frame.pow(2).sum(-1)
    if kind == "DIoU":
        return 1 - iou + centres
    v = 4 / math.pi ** 2 * (torch.atan(wb[:, 0] / wb[:, 1]) - torch.atan(wa[:, 0] / wa[:, 1])) ** 2
    with torch.no_grad():
        alpha = v / (1 - iou + v + 1e-9)
    return 1 - iou + centres + alpha * v


# ---------------------------------------------------------------- 3. the race
KINDS = ("L1", "IoU", "GIoU", "DIoU", "CIoU")


def race(kind, start, target, steps=200, rate=.1):
    """Gradient descent on the four numbers of every box. As in the paper of Zheng and colleagues,
    the step is larger while the fit is bad: gradient x (2 - IoU). Returns the boxes after every step."""
    box, path = start.clone(), [start.clone()]
    for step in range(steps):
        box.requires_grad_(True)
        gradient, = torch.autograd.grad(box_loss(kind, box, target).sum(), box)
        with torch.no_grad():
            fit = 1 - box_loss("IoU", box, target)
            slower = 1 if step < .8 * steps else .1 if step < .9 * steps else .01
            box = box - rate * slower * (2 - fit)[:, None] * gradient
        path.append(box.clone())
    return torch.stack(path)


def many_starts():
    """7 target shapes with area 1, and 5,000 x 7 x 7 wrong boxes around them would be the full test of the paper.
    We take 500 places, so that it runs in seconds."""
    torch.manual_seed(0)
    r, angle = 3 * torch.rand(500).sqrt(), 2 * math.pi * torch.rand(500)
    place = torch.stack([10 + r * angle.cos(), 10 + r * angle.sin()], 1)
    shapes = torch.tensor([1 / 4, 1 / 3, 1 / 2, 1, 2, 3, 4])                     # width divided by height
    sizes = torch.tensor([.5, .67, .75, 1, 1.33, 1.5, 2])
    box = lambda c, area, ratio: torch.cat([c - torch.stack([(area * ratio).sqrt(), (area / ratio).sqrt()], -1) / 2, c + torch.stack([(area * ratio).sqrt(), (area / ratio).sqrt()], -1) / 2], -1)
    P, S, R, T = torch.meshgrid(torch.arange(500.), sizes, shapes, shapes, indexing="ij")
    return box(place[P.flatten().long()], S.flatten(), R.flatten()), box(torch.full((P.numel(), 2), 10.), torch.ones(P.numel()), T.flatten())


if __name__ == "__main__":
    from torchvision.ops import complete_box_iou_loss, distance_box_iou_loss, generalized_box_iou_loss
    torch.manual_seed(2)
    a, b = torch.rand(1000, 4), torch.rand(1000, 4)
    a, b = torch.cat([a[:, :2], a[:, :2] + a[:, 2:] + .05], 1), torch.cat([b[:, :2], b[:, :2] + b[:, 2:] + .05], 1)
    for kind, theirs in (("GIoU", generalized_box_iou_loss), ("DIoU", distance_box_iou_loss), ("CIoU", complete_box_iou_loss)):
        ours, mine = box_loss(kind, a, b), [1 - box_scores(p, q)[KINDS.index(kind) - 1] for p, q in zip(a.tolist(), b.tolist())]
        print(f"{kind}: PyTorch against torchvision {float((ours - theirs(a, b)).abs().max()):.6f}, NumPy against torchvision {float((torch.tensor(mine) - theirs(a, b)).abs().max()):.6f}")

    start, target = many_starts()
    apart = box_loss("IoU", start, target) > .999999
    print(f"\n{len(start):,d} wrong boxes, {int(apart.sum()):,d} of them don't touch the right box")
    print("loss   mean IoU after    10     50    100    200 steps | well placed (IoU above 0.9) | of those that didn't touch")
    for kind in KINDS:
        path = race(kind, start, target)
        fit = 1 - torch.stack([box_loss("IoU", p, target) for p in path])
        print(f"{kind:5s}               {fit[10].mean():6.2f} {fit[50].mean():6.2f} {fit[100].mean():6.2f} {fit[200].mean():6.2f}       | {100 * (fit[200] > .9).float().mean():5.1f} %                     | {100 * (fit[200][apart] > .9).float().mean():5.1f} %")
