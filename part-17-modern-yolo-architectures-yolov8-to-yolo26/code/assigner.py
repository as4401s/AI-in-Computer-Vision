"""Which places are responsible for one object? The task-aligned assigner, on a real car.

What it does:    asks both heads of YOLO26n about one black car, and calculates score^0.5 x IoU^6 for every place inside of it
What it needs:   the packages of code/yolo_tools.py
What to expect:  the best ten places, the one place of the second head, and a comparison with the package ultralytics
"""
import torch
from torchvision.ops import box_iou
from yolo_tools import load, photo, places, square, truth, two_heads


def alignment(centres, boxes, scores, car, alpha=0.5, beta=6.0):
    """How well does every place fit to this object? Places outside of the true box get zero."""
    x, y = centres.T
    inside = (x > car[0]) & (y > car[1]) & (x < car[2]) & (y < car[3])
    iou = box_iou(car[None], boxes)[0]                      # does the box fit?
    metric = scores ** alpha * iou ** beta                  # both must be good
    return metric * inside, iou


if __name__ == "__main__":
    model, image = load(), photo("street.jpg")
    name, box = [t for t in truth("street.jpg") if t[0] == "car" and abs(t[1][0] - 177) < 2][0]
    car, number = torch.tensor(box), {v: k for k, v in model.names.items()}[name]
    centres, strides = places()
    _, scale, bars = square(image)
    centres = (centres - torch.tensor(bars)) / scale        # places in pixels of the photo
    heads = two_heads(model, image)

    boxes, scores = heads["one2many"]
    metric, iou = alignment(centres, boxes, scores[:, number], car)
    print(f"true box of the black car: {[round(v) for v in box]}, places inside: {int((metric > 0).sum())}")
    best = metric.topk(10).indices
    for n, i in enumerate(best, 1):
        print(f"{n:2d}. place ({centres[i, 0]:.0f}, {centres[i, 1]:.0f}) step {strides[i]:.0f}   score {scores[i, number]:.2f}   IoU {iou[i]:.2f}   metric {metric[i]:.2f}")
    rest = metric.topk(11).values[10]
    print(f"all other {int((metric > 0).sum()) - 10} places together: the best of them has only {rest:.2f}")

    one_box, one_score = heads["one2one"]
    m1, iou1 = alignment(centres, one_box, one_score[:, number], car)
    j = int(m1.argmax())
    rank = int((metric > metric[j]).sum()) + 1
    print(f"second head: place ({centres[j, 0]:.0f}, {centres[j, 1]:.0f}), score {one_score[j, number]:.2f}, IoU {iou1[j]:.2f}, box {[round(v) for v in one_box[j].tolist()]}")
    print(f"             distances in steps {[round(v, 2) for v in (torch.cat([centres[j] - one_box[j, :2], one_box[j, 2:] - centres[j]]) / strides[j]).tolist()]}, it is number {rank} in the list of the first head")

    from ultralytics.utils.tal import TaskAlignedAssigner     # the finished assigner, with the same ten places?
    tal = TaskAlignedAssigner(topk=10, num_classes=80, alpha=.5, beta=6.)
    chosen = tal(scores[None], boxes[None], centres, torch.tensor([[[number]]]), car[None, None], torch.ones(1, 1, 1))[3][0]
    print("same ten places as in the package:", set(best.tolist()) == set(torch.where(chosen)[0].tolist()))
