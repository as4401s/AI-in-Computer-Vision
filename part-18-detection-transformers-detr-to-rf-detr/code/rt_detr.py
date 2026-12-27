"""RT-DETR: a hybrid encoder, the best 300 places as queries, and a decoder that can stop earlier.

What it needs:   torch, torchvision, transformers, opencv-python
What to expect:  the parameters of every part, where the queries start, and how many boxes there are after each decoder layer
"""
import cv2
import torch
from transformers import RTDetrForObjectDetection
from detr_tools import corners, photo
from queries import doubles


def load_rt_detr():
    """RT-DETR with a ResNet-50 backbone, trained on COCO (Apache 2.0). The weights are downloaded once (about 170 MB)."""
    return RTDetrForObjectDetection.from_pretrained("PekingU/rtdetr_r50vd").eval()


def square(image, size=640):
    """The photo is stretched to 640 x 640 pixels. The colours go from 0 to 1."""
    x = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)[:, :, ::-1].copy()
    return torch.from_numpy(x).permute(2, 0, 1).float()[None] / 255


@torch.no_grad()
def look(model, image):
    """The 300 starting places [300, 3] (which map, x, y in pixels), and the boxes after every decoder layer."""
    h, w = image.shape[:2]
    out = model(pixel_values=square(image))
    best = out.enc_outputs_class[0].amax(-1).topk(300).indices
    places = []
    for i in best.tolist():
        level, first, n = (0, 0, 80) if i < 6400 else (1, 6400, 40) if i < 8000 else (2, 8000, 20)
        row, col = divmod(i - first, n)
        places.append((level, (col + .5) / n * w, (row + .5) / n * h))
    layers = []
    for logits, box in zip(out.intermediate_logits[0], out.intermediate_reference_points[0]):
        score, name = logits.sigmoid().max(-1)
        layers.append((name, score, corners(box) * torch.tensor([w, h, w, h])))
    return places, layers


if __name__ == "__main__":
    model = load_rt_detr()
    m = model.model
    count = lambda *parts: sum(p.numel() for part in parts for p in part.parameters())
    print(f"backbone {count(m.backbone):,}   hybrid encoder {count(m.encoder_input_proj, m.encoder):,}   decoder {count(m.decoder_input_proj, m.decoder):,}   together {count(model):,}")
    for name in ("street.jpg", "luggage.jpg"):
        places, layers = look(model, photo(name))
        print(name, "- starting places on the fine, middle and coarse map:", [sum(p[0] == i for p in places) for i in range(3)])
        for i, (label, score, box) in enumerate(layers):
            keep = score > .5
            print(f"   layer {i + 1}: {int(keep.sum())} boxes, {doubles(label[keep], box[keep])} doubles")
