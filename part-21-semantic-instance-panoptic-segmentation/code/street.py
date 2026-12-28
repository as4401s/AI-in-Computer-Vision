"""One street photo, three answers: a name for every pixel, a mask for every thing, and both together.

What it needs:   torch, torchvision, transformers, numpy, opencv-python; about 550 MB of weights in the first run
What to expect:  the lists of the three networks, and three painted photos in data/results
"""
import json
import pathlib
import time

import cv2
import numpy as np
import torch
import torchvision
from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "results"
MEAN, STD = np.array([.485, .456, .406]), np.array([.229, .224, .225])
SEG, DET = torchvision.models.segmentation, torchvision.models.detection
resize = torch.nn.functional.interpolate


def tensor(photo):
    """The photo as the networks like it: red, green, blue first, and brightness around zero."""
    return torch.tensor(((photo / 255 - MEAN) / STD).transpose(2, 0, 1)[None], dtype=torch.float32)


def semantic(photo):
    """DeepLabV3: one name for every pixel. Two people next to each other become one area."""
    kind = SEG.DeepLabV3_ResNet50_Weights.DEFAULT
    net = SEG.deeplabv3_resnet50(weights=kind).eval()
    scores = net(tensor(photo))["out"][0]                       # 21 maps, one for every name
    names = scores.argmax(0).numpy()                            # the best name for every pixel
    return names, kind.meta["categories"]


def instance(photo, sure=.7):
    """Mask R-CNN: a box, a name, a certainty and a small mask for every thing."""
    kind = DET.MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    net = DET.maskrcnn_resnet50_fpn_v2(weights=kind).eval()
    out = net([torch.tensor(photo.transpose(2, 0, 1) / 255).float()])[0]
    keep = out["scores"] > sure
    names = [kind.meta["categories"][i] for i in out["labels"][keep]]
    masks = out["masks"][keep, 0].numpy() > .5                  # a pixel belongs to the thing: yes or no
    return masks, names, out["scores"][keep].tolist(), out["boxes"][keep].numpy()


def oneformer(photo, task="panoptic"):
    """OneFormer: 150 queries, and every query gives a name and a mask for the whole photo."""
    name = "shi-labs/oneformer_ade20k_swin_tiny"
    net = OneFormerForUniversalSegmentation.from_pretrained(name).eval()
    words = OneFormerProcessor.from_pretrained(name).tokenizer(f"the task is {task}", padding="max_length", max_length=77)
    out = net(pixel_values=tensor(photo), task_inputs=torch.tensor([words["input_ids"]]))
    return net, out


def panoptic(classes, masks, shape, sure=.5):
    """From the queries to one picture: every pixel goes to exactly one query."""
    certainty, name = classes.softmax(-1)[:, :-1].max(-1)       # the best name of every query
    keep = certainty > sure                                     # most queries say: nothing here
    certainty, name = certainty[keep], name[keep]
    masks = resize(masks[None, keep], shape, mode="bilinear")[0].sigmoid()
    owner = (certainty[:, None, None] * masks).argmax(0)        # who is the surest at this pixel?
    parts = []
    for i in range(len(name)):
        area = (owner == i) & (masks[i] > .5)
        if area.sum() > .8 * (masks[i] > .5).sum() and area.sum() > 50:
            parts.append((int(name[i]), float(certainty[i]), area.numpy()))
    return parts


def paint(photo, areas, colours):
    """Paints every area with its own colour, and draws a light edge."""
    out = photo * .45
    for area, colour in zip(areas, colours):
        out[area] = photo[area] * .4 + np.array(colour) * .6
        edge = area & ~cv2.erode(area.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        out[edge] = 235
    return out.clip(0, 255).astype(np.uint8)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    OUT.mkdir(exist_ok=True)
    photo = cv2.imread(str(DATA / "street.jpg"))[..., ::-1].copy()
    colours = np.random.default_rng(4).integers(60, 255, (200, 3))
    save = lambda name, a: cv2.imwrite(str(OUT / name), a[..., ::-1])

    start = time.time()
    names, words = semantic(photo)
    print(f"DeepLabV3, {time.time() - start:.1f} seconds: one name for every pixel")
    for i, n in zip(*np.unique(names, return_counts=True)):
        areas = cv2.connectedComponents((names == i).astype(np.uint8))[0] - 1
        print(f"   {words[i]:16s}{100 * n / names.size:6.1f} % of the photo, {areas} areas")
    save("semantic.jpg", paint(photo, [names == i for i in range(1, 21)], colours))

    start = time.time()
    masks, things, sure, boxes = instance(photo)
    print(f"Mask R-CNN, {time.time() - start:.1f} seconds: {len(things)} things")
    print("   " + ", ".join(f"{t} {s:.2f}" for t, s in zip(things, sure)))
    save("instance.jpg", paint(photo, masks, colours))
    np.savez_compressed(OUT / "instance.npz", masks=masks, boxes=boxes, names=things, sure=sure)

    start = time.time()
    net, out = oneformer(photo)
    parts = panoptic(out.class_queries_logits[0], out.masks_queries_logits[0], photo.shape[:2])
    print(f"OneFormer, {time.time() - start:.1f} seconds: {len(parts)} parts, one for every pixel")
    words = [net.config.id2label[p[0]].split(",")[0] for p in parts]
    print("   " + ", ".join(f"{w} {p[1]:.2f}" for w, p in zip(words, parts)))
    print(f"   covered: {100 * np.any([p[2] for p in parts], 0).mean():.1f} % of all pixels")
    save("panoptic.jpg", paint(photo, [p[2] for p in parts], colours))
    ids = np.zeros(photo.shape[:2], np.uint8)
    for i, p in enumerate(parts, 1):
        ids[p[2]] = i
    cv2.imwrite(str(OUT / "panoptic_ids.png"), ids)
    json.dump([[i, w, round(p[1], 3)] for i, (w, p) in enumerate(zip(words, parts), 1)], open(OUT / "panoptic.json", "w"))
