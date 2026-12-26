"""How YOLOv8 writes one side of a box: as 16 probabilities, not as one number.

What it does:    shows the 16 bins for the four sides of a car and of a person, and calculates the distribution focal loss
What it needs:   the packages of code/yolo_tools.py
What to expect:  small bar charts made of text, and "same as in the package: True"
"""
import torch
from yolo_tools import load, photo, places, square


def distance(sixteen):
    """Sixteen raw numbers become one distance, measured in steps."""
    p = sixteen.softmax(-1)                                  # sixteen probabilities, together one
    bins = torch.arange(16.)                                 # 0, 1, 2, ... 15 steps
    return (p * bins).sum(-1), p                             # the expected value


def dfl_loss(sixteen, target):
    """Li and colleagues, 2020: the two bins next to the true distance should get all the votes."""
    log_p = sixteen.log_softmax(-1)
    low = target.floor().long()                              # the bin before the true distance
    part = target - low                                      # how far we are on the way to the next bin
    return -((1 - part) * log_p.gather(-1, low[..., None])[..., 0] + part * log_p.gather(-1, low[..., None] + 1)[..., 0])


@torch.no_grad()
def sides(model, image):
    """For all 8,400 places: 4 sides x 16 raw numbers, and the 80 scores."""
    _, out = model(square(image)[0])
    return out["boxes"][0].T.reshape(-1, 4, 16), out["scores"][0].T.sigmoid()


if __name__ == "__main__":
    model, image = load("yolov8n.pt"), photo("street.jpg")
    raw, scores = sides(model, image)
    centres, strides = places()
    centres = centres - torch.tensor(square(image)[2])
    for name, x, y in (("car", 216, 334), ("person", 132, 258)):
        number = {v: k for k, v in model.names.items()}[name]
        i = int(((centres - torch.tensor([x, y])).abs().sum(1) + (1 - scores[:, number]) * 9).argmin())
        d, p = distance(raw[i])
        print(f"\n{name}, place ({centres[i, 0]:.0f}, {centres[i, 1]:.0f}), step {strides[i]:.0f} pixels, score {scores[i, number]:.2f}")
        for side, dist, bins in zip(("left", "top", "right", "bottom"), d, p):
            bar = " ".join(f"{100 * v:2.0f}" for v in bins[:8])
            print(f"  {side:7s} bins 0 to 7 in percent: {bar}   -> {dist:.2f} steps = {dist * strides[i]:.0f} pixels")

    votes = torch.log(torch.tensor([1e-9, 1e-9, .2, .7, .1] + [1e-9] * 11))
    print(f"\nloss for the example of the video: {dfl_loss(votes, torch.tensor(2.8)):.2f}")
    from ultralytics.utils.loss import DFLoss
    some, target = torch.randn(50, 4, 16), torch.rand(50, 4) * 14
    print("same as in the package:", torch.allclose(dfl_loss(some, target).mean(1), DFLoss(16)(some.view(-1, 16), target)[:, 0], atol=1e-5))
