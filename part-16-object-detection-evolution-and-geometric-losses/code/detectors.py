"""Three well-known detectors, ready to use, and a look inside of each one.

Faster R-CNN (two stages, with anchors), RetinaNet (one stage, with anchors) and FCOS (one stage, without anchors).
All three use the same backbone, a ResNet-50 with a feature pyramid, so the comparison is fair.
The weights come from torchvision (BSD 3-Clause) and were trained on the COCO photos. They are downloaded once (430 MB together).
The photos come from COCO val2017 and are downloaded once, too.

What it needs:   torch, torchvision, pillow
Run it alone:    python code/detectors.py      prints the shapes and the number of parameters of every block
"""
from pathlib import Path
from urllib.request import urlretrieve
import torch
from PIL import Image
from torchvision.models.detection import (FCOS_ResNet50_FPN_Weights, FasterRCNN_ResNet50_FPN_Weights, RetinaNet_ResNet50_FPN_Weights,
                                          fasterrcnn_resnet50_fpn, fcos_resnet50_fpn, retinanet_resnet50_fpn)
from torchvision.transforms.functional import to_tensor

DATA = Path(__file__).resolve().parents[1] / "data"
COCO = {"street.jpg": 210273, "luggage.jpg": 475678, "road.jpg": 227511, "zebras.jpg": 218424}      # photos of COCO val2017
NAMES = FasterRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]
BUILD = {"Faster R-CNN": (fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.COCO_V1),
         "RetinaNet": (retinanet_resnet50_fpn, RetinaNet_ResNet50_FPN_Weights.COCO_V1),
         "FCOS": (fcos_resnet50_fpn, FCOS_ResNet50_FPN_Weights.COCO_V1)}


def load(name):
    """A trained detector in test mode."""
    build, weights = BUILD[name]
    return build(weights=weights).eval()


def photo(name):
    """A photo as a tensor [3, height, width] with values from 0 to 1. The four COCO photos are downloaded once."""
    path = Path(name) if Path(name).exists() else DATA / name
    if name in COCO and not path.exists():
        urlretrieve(f"http://images.cocodataset.org/val2017/{COCO[name]:012d}.jpg", path)
    return to_tensor(Image.open(path).convert("RGB"))


@torch.no_grad()
def features(model, x):
    """The photo in the size that the network wants, and the maps of the pyramid."""
    batch, _ = model.transform([x])
    maps = model.backbone(batch.tensors)
    return batch, list(maps.values())


def count(module):
    return sum(p.numel() for p in module.parameters())


if __name__ == "__main__":
    x = photo("street.jpg")
    print("photo", list(x.shape))
    for name in BUILD:
        model = load(name)
        batch, maps = features(model, x)
        print(f"\n{name}: {count(model):,d} parameters")
        print("  resized photo with a border:", list(batch.tensors.shape[1:]))
        body, y = model.backbone.body, batch.tensors
        with torch.no_grad():
            for key, value in body(y).items():
                print(f"  ResNet-50, output {int(key) + (2 if name == 'Faster R-CNN' else 3)}: {list(value.shape[1:])}")
        first = 2 if name == "Faster R-CNN" else 3
        print("  pyramid:", ", ".join(f"P{first + i} {list(m.shape[1:])}" for i, m in enumerate(maps)))
        print(f"  parameters: ResNet-50 {count(body):,d}, pyramid {count(model.backbone.fpn):,d}")
        if name == "Faster R-CNN":
            print(f"  region proposal network {count(model.rpn):,d}, box head {count(model.roi_heads):,d}")
            places = sum(m.shape[-1] * m.shape[-2] for m in maps)
            print(f"  places {places:,d}, anchors {3 * places:,d}")
        else:
            places = sum(m.shape[-1] * m.shape[-2] for m in maps)
            head = model.head
            print(f"  part for the names {count(head.classification_head):,d}, part for the boxes {count(head.regression_head):,d}")
            print(f"  places {places:,d}, guesses {places * (9 if name == 'RetinaNet' else 1):,d}")
