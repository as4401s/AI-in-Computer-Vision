"""Non-maximum suppression: one box per object. In NumPy, in PyTorch, and the soft version.

What it does:    greedy NMS and Soft-NMS from scratch, compared with torchvision, and the time for more and more boxes
What it needs:   numpy, torch, torchvision
What to expect:  a small table after about 20 seconds (your times will be different)
Boxes are written as [left, top, right, bottom].
"""
import time
import numpy as np
import torch


def nms_numpy(boxes, scores, threshold=.5):
    """The same steps as with a pen: take the best box, cross out everything that covers it too much, repeat."""
    order, keep = scores.argsort()[::-1], []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(best)
        w = np.minimum(boxes[best, 2], boxes[rest, 2]) - np.maximum(boxes[best, 0], boxes[rest, 0])
        h = np.minimum(boxes[best, 3], boxes[rest, 3]) - np.maximum(boxes[best, 1], boxes[rest, 1])
        shared = w.clip(0) * h.clip(0)
        iou = shared / (area[best] + area[rest] - shared)
        order = rest[iou <= threshold]
    return np.array(keep, dtype=int)


def iou_with(box, boxes):
    """IoU of one box with many boxes."""
    wh = (torch.minimum(box[2:], boxes[:, 2:]) - torch.maximum(box[:2], boxes[:, :2])).clamp(min=0)
    shared = wh.prod(1)
    return shared / ((box[2:] - box[:2]).prod() + (boxes[:, 2:] - boxes[:, :2]).prod(1) - shared)


def greedy_nms(boxes, scores, threshold=.5):
    """The same in PyTorch, for at least one box."""
    order, keep = scores.argsort(descending=True, stable=True), []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(best)
        order = rest[iou_with(boxes[best], boxes[rest]) <= threshold]
    return torch.stack(keep)


def soft_nms(boxes, scores, sigma=.5, minimum=.05):
    """Soft-NMS (Bodla and colleagues, 2017): nothing is deleted. The score of a covered box goes down."""
    scores, left, keep, value = scores.clone(), torch.arange(len(boxes)), [], []
    while len(left):
        i = scores[left].argmax()
        best = left[i]
        if scores[best] < minimum:
            break
        keep.append(best)
        value.append(scores[best].clone())
        left = torch.cat([left[:i], left[i + 1:]])
        scores[left] *= torch.exp(-iou_with(boxes[best], boxes[left]) ** 2 / sigma)
    return torch.stack(keep), torch.stack(value)


def many_boxes(n, objects=30, seed=0):
    """n boxes around a few objects, as a detector makes them."""
    g = torch.Generator().manual_seed(seed)
    centre, size = 600 * torch.rand(objects, 2, generator=g), 30 + 90 * torch.rand(objects, 2, generator=g)
    k = torch.randint(objects, (n,), generator=g)
    c, s = centre[k] + 8 * torch.randn(n, 2, generator=g), size[k] * (1 + .1 * torch.randn(n, 2, generator=g))
    return torch.cat([c - s / 2, c + s / 2], 1), torch.rand(n, generator=g)


if __name__ == "__main__":
    from torchvision.ops import nms
    torch.set_num_threads(1)
    b, s = many_boxes(2000)
    ours, theirs, third = greedy_nms(b, s), nms(b, s, .5), torch.from_numpy(nms_numpy(b.numpy(), s.numpy()))
    print("2,000 boxes, kept:", len(ours), "| same as torchvision:", torch.equal(ours, theirs), "| NumPy the same:", torch.equal(third, theirs))
    print("\nboxes     time on one processor core")
    for n in (100, 1000, 10_000, 50_000):
        b, s = many_boxes(n, objects=max(10, n // 20))
        t = []
        for _ in range(5):
            start = time.perf_counter()
            kept = nms(b, s, .5)
            t.append(time.perf_counter() - start)
        print(f"{n:6,d}    {1000 * sorted(t)[2]:8.2f} ms, {len(kept):,d} kept")
