"""What do the 100 object queries do? How many find something, and how do the doubles disappear from layer to layer?

What it needs:   torch, torchvision, transformers, opencv-python (and ultralytics only for the 128 photos of COCO128)
What to expect:  the boxes after each of the six decoder layers, and how many queries find something in 128 photos
"""
import torch
from torchvision.ops import box_iou
from detr_tools import answers, corners, load_detr, photo, prepare


@torch.no_grad()
def after_every_layer(model, image):
    """Names, scores and boxes after each decoder layer. The two heads can read every layer, because all of them were trained."""
    m = model.model
    out = model(pixel_values=prepare(image), output_hidden_states=True)
    result = []
    for i, h in enumerate(out.decoder_hidden_states[1:]):
        h = out.last_hidden_state if i == 5 else m.decoder.layernorm(h)
        score, name = model.class_labels_classifier(h)[0].softmax(-1)[:, :-1].max(-1)
        result.append((name, score, corners(model.bbox_predictor(h)[0].sigmoid())))
    return result


def doubles(name, box):
    """How many boxes have another box with the same name at nearly the same place (IoU above 0.7)?"""
    iou = box_iou(box, box).fill_diagonal_(0)
    return int(((iou > .7) & (name[:, None] == name[None])).any(1).sum())


if __name__ == "__main__":
    model = load_detr()
    for photo_name in ("luggage.jpg", "street.jpg"):
        print(photo_name)
        for i, (name, score, box) in enumerate(after_every_layer(model, photo(photo_name))):
            keep = score > .5
            print(f"   layer {i + 1}: {int(keep.sum()):2d} boxes, {doubles(name[keep], box[keep]):2d} of them have a double")
    print("zebras.jpg")
    prob, box = answers(model, photo("zebras.jpg"))
    score, name = prob[:, :-1].max(-1)
    for q in score.argsort(descending=True)[:5]:
        print(f"   query {int(q):2d}: {model.config.id2label[int(name[q])]} {score[q]:.2f}")
    try:
        from pathlib import Path
        from ultralytics.data.utils import check_det_dataset
        files = sorted(Path(check_det_dataset("coco128.yaml")["train"]).glob("*.jpg"))
    except ImportError:
        files = []
    if files:
        used = torch.zeros(100)
        for f in files:
            used += answers(model, photo(str(f)))[0][:, :-1].amax(-1) > .7
        print(f"{len(files)} photos: on average, {used.sum() / len(files):.1f} of the 100 queries find an object")
