"""Denoising: true boxes are pushed away, and RT-DETR has to repair them. This is how it was trained.

What it needs:   torch, torchvision, transformers, opencv-python
What to expect:  how well the boxes fit before and after the decoder, for boxes that are near and boxes that are far
"""
import torch
from torchvision.ops import box_iou
import transformers.models.rt_detr.modeling_rt_detr as package
from detr_tools import centres, corners, photo, truth
from rt_detr import load_rt_detr, square


def repair(model, name, seed=3):
    """Push the true boxes of a photo away and let the decoder repair them. Returns a list of dictionaries, one per box."""
    seen, make = {}, package.get_contrastive_denoising_training_group

    def watch(*a, **k):
        seen["group"] = make(*a, **k)                          # the package makes the wrong boxes; we only take a copy
        return seen["group"]

    package.get_contrastive_denoising_training_group = watch
    image = photo(name)
    size = torch.tensor([image.shape[1], image.shape[0]] * 2)
    names, true = truth(name)
    labels = [{"class_labels": torch.tensor([model.config.label2id[n] for n in names]), "boxes": centres(true / size)}]
    torch.manual_seed(seed)
    model.model.training = True                                # only this switch: the wrong boxes are used in the training only
    with torch.no_grad():
        out = model.model(pixel_values=square(image), labels=labels)
    model.model.training = False
    package.get_contrastive_denoising_training_group = make
    _, wrong, _, info = seen["group"]
    n, near = info["dn_num_split"][0], set(info["dn_positive_idx"][0].tolist())
    wrong = corners(wrong[0, :n].sigmoid()) * size
    fixed = corners(out.intermediate_reference_points[0, -1, :n]) * size
    score = out.intermediate_logits[0, -1, :n].sigmoid().amax(-1)
    goal = true.repeat(n // len(true), 1)
    before, after = box_iou(wrong, goal).diagonal(), box_iou(fixed, goal).diagonal()
    return [dict(near=i in near, goal=i % len(true), wrong=wrong[i], fixed=fixed[i], before=float(before[i]), after=float(after[i]), score=float(score[i])) for i in range(n)]


if __name__ == "__main__":
    model = load_rt_detr()
    for name in ("luggage.jpg", "street.jpg", "zebras.jpg"):
        boxes = repair(model, name)
        for near in (True, False):
            group = [b for b in boxes if b["near"] == near]
            mean = lambda k: sum(b[k] for b in group) / len(group)
            print(f"{name:12s} {'near' if near else 'far ':4s} {len(group):3d} boxes: overlap before {mean('before'):.2f}, after {mean('after'):.2f}, score {mean('score'):.2f}")
