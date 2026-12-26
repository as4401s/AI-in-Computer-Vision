"""The focal loss in five lines, for one name at a time.

What it does:    turns the scores of a detector into probabilities, and makes the loss of easy answers very small
What it needs:   torch, torchvision (only for the comparison)
What to expect:  a small table, and "same as torchvision: True"
"""
import torch


def focal_loss(scores, target):
    """target is 1 where the object is, and 0 for background. Version of Lin and colleagues, 2017, with gamma = 2."""
    p = scores.sigmoid()                                          # scores become probabilities
    p_right = torch.where(target == 1, p, 1 - p)                  # probability of the right answer
    cross_entropy = -p_right.log()
    alpha = torch.where(target == 1, 0.25, 0.75)                  # fixed weights: objects and background
    return alpha * (1 - p_right) ** 2 * cross_entropy


if __name__ == "__main__":
    from torchvision.ops import sigmoid_focal_loss
    scores = torch.tensor([-4.6, -2.2, 2.2, -2.2])
    target = torch.tensor([0, 0, 1, 1])
    loss = focal_loss(scores, target)
    for s, t, l in zip(scores, target, loss):
        p = float(s.sigmoid())
        print(f"{'object    ' if t else 'background'} right with {p if t else 1 - p:4.0%}   loss {l:.6f}")
    print("same as torchvision:", torch.allclose(loss, sigmoid_focal_loss(scores, target.float())))
