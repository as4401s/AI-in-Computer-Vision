"""Small helpers for the other scripts: load DETR, prepare a photo, and read its 100 answers.

What it needs:   torch, torchvision, transformers (tested with version 5.27.1), opencv-python
What to expect:  run alone, it prints how one photo goes into the network and what comes out
"""
import json
import warnings
from pathlib import Path
from urllib.request import urlretrieve
import cv2
import torch
from transformers import DetrForObjectDetection
from transformers.utils import logging

warnings.filterwarnings("ignore")
logging.set_verbosity_error()
logging.disable_progress_bar()
DATA = Path(__file__).resolve().parent.parent / "data"
WEB = {"street.jpg": "http://images.cocodataset.org/val2017/000000210273.jpg",
       "luggage.jpg": "http://images.cocodataset.org/val2017/000000475678.jpg",
       "zebras.jpg": "http://images.cocodataset.org/val2017/000000218424.jpg"}
MEAN, STD = torch.tensor([.485, .456, .406])[:, None, None], torch.tensor([.229, .224, .225])[:, None, None]


def load_detr(**options):
    """DETR with a ResNet-50 backbone, trained on COCO (Apache 2.0). The weights are downloaded once (about 160 MB)."""
    return DetrForObjectDetection.from_pretrained("facebook/detr-resnet-50", **options).eval()


def photo(name):
    """A photo as height x width x 3 (blue, green, red). The COCO photos are downloaded once."""
    path = Path(name) if Path(name).exists() else DATA / name
    if name in WEB and not path.exists():
        urlretrieve(WEB[name], path)
    return cv2.imread(str(path))


def truth(name):
    """The labels of a photo: the names, and the boxes as left, top, right, bottom in pixels."""
    objects = json.loads((DATA / "truth.json").read_text())[name]["objects"]
    return [o["name"] for o in objects], torch.tensor([o["box"] for o in objects], dtype=torch.float32)


def prepare(image, short=800, long=1333):
    """Make the shorter side 800 pixels long (the longer one at most 1,333), and normalise the colours."""
    h, w = image.shape[:2]
    scale = min(short / min(h, w), long / max(h, w))
    image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255
    return ((x - MEAN) / STD)[None]


def corners(box):
    """Centre, width, height -> left, top, right, bottom."""
    return torch.cat([box[..., :2] - box[..., 2:] / 2, box[..., :2] + box[..., 2:] / 2], -1)


def centres(box):
    """Left, top, right, bottom -> centre, width, height."""
    return torch.cat([(box[..., :2] + box[..., 2:]) / 2, box[..., 2:] - box[..., :2]], -1)


@torch.no_grad()
def answers(model, image):
    """All 100 answers: for each one the probabilities [100, 92] and the box [100, 4], as parts of the photo (0 to 1)."""
    out = model(pixel_values=prepare(image))
    return out.logits[0].softmax(-1), out.pred_boxes[0]


if __name__ == "__main__":
    model = load_detr()
    for name in ("bottles.jpg", "street.jpg", "zebras.jpg", "luggage.jpg"):
        image = photo(name)
        prob, box = answers(model, image)
        score = prob[:, :-1].amax(-1)                          # the last entry means "no object"
        print(f"{name:12s} {image.shape[1]} x {image.shape[0]} -> network {list(prepare(image).shape)}"
              f"   sure of an object (above 0.7): {int((score > .7).sum())} of {len(score)}")
