"""Hungarian matching: which of the 100 answers belongs to which object?

What it needs:   torch, torchvision, transformers, scipy, opencv-python
What to expect:  the cost table for three bottles, the best plan, and how long the Hungarian algorithm takes.
                 python matcher.py luggage.jpg     the same for another photo with labels
"""
import sys
import time
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.ops import generalized_box_iou
from detr_tools import answers, centres, corners, load_detr, photo, truth


def matcher(scores, boxes, labels, true_boxes):
    """scores [100, 92], boxes [100, 4]; labels [n], true_boxes [n, 4]. Boxes: centre, width, height, as parts of the photo.

    Returns the best plan (rows = answers, cols = objects), and the three parts of the cost."""
    cost_name = -scores[:, labels]
    cost_box = torch.cdist(boxes, true_boxes, p=1)
    cost_overlap = -generalized_box_iou(corners(boxes), corners(true_boxes))
    rows, cols = linear_sum_assignment(cost_name + 5 * cost_box + 2 * cost_overlap)
    return (rows, cols), (cost_name, cost_box, cost_overlap)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "bottles.jpg"
    model, image = load_detr(), photo(name)
    h, w = image.shape[:2]
    scores, boxes = answers(model, image)
    names, true_boxes = truth(name)
    labels = torch.tensor([model.config.label2id[n] for n in names])
    true_boxes = centres(true_boxes / torch.tensor([w, h, w, h]))
    (rows, cols), (n, b, o) = matcher(scores, boxes, labels, true_boxes)
    cost = n + 5 * b + 2 * o
    print(f"cost table: {cost.shape[0]} answers x {cost.shape[1]} objects")
    for r, c in sorted(zip(rows, cols), key=lambda q: q[1]):
        print(f"{names[c]} {c + 1} <- answer {r:2d}   name {scores[r, labels[c]]:.2f}   distance {b[r, c]:.3f}"
              f"   GIoU {-o[r, c]:.2f}   cost {cost[r, c]:.2f}")
    r, c = rows[list(cols).index(1)], 0                        # the answer of object 2, compared with object 1
    print(f"wrong line: answer {r} to {names[c]} 1:   name {scores[r, labels[c]]:.2f}   distance {b[r, c]:.3f}"
          f"   GIoU {-o[r, c]:.2f}   cost {cost[r, c]:.2f}")
    table = torch.rand(100, 100).numpy()
    t = time.perf_counter()
    for _ in range(100):
        linear_sum_assignment(table)
    print(f"Hungarian algorithm for 100 x 100: {(time.perf_counter() - t) * 10:.2f} ms")
