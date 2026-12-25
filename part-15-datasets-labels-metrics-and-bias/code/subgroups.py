"""One number for everybody is not enough: how well are people found, sliced by subgroup?

What it does : 1. takes the 857 photos of COCO val2017 that have the licence CC BY 2.0, and a trained detector that finds people
               2. matches every found box with the real boxes (IoU of at least 0.5), and counts precision, recall and average precision
               3. the same again for subgroups: large and small people, few and many people in one photo, bright and dark photos
What it needs: numpy, torch, torchvision, opencv-python. Downloads the labels (241 MB), 857 photos (138 MB) and the network (74 MB).
               About 10 minutes without a graphics card
Run          : python code/subgroups.py
"""
import io
import json
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn

from metrics import average_precision, iou

DATA = Path(__file__).resolve().parent.parent / "data"
COCO = "https://s3.amazonaws.com/images.cocodataset.org/"
PERSON = 1


def load():
    """All photos with the licence CC BY 2.0, and all boxes of people in them."""
    file = DATA / "instances_val2017.json"
    if not file.exists():
        packed = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(COCO + "annotations/annotations_trainval2017.zip").read()))
        file.write_bytes(packed.read("annotations/instances_val2017.json"))
    labels = json.loads(file.read_text())
    photos = {p["id"]: dict(file=p["file_name"], size=(p["width"], p["height"]), people=[], crowds=[]) for p in labels["images"] if p["license"] == 4}
    for a in labels["annotations"]:
        if a["image_id"] in photos and a["category_id"] == PERSON:
            x, y, w, h = a["bbox"]
            photos[a["image_id"]]["crowds" if a["iscrowd"] else "people"].append(dict(box=(x, y, x + w, y + h), area=a["area"]))
    (DATA / "photos").mkdir(exist_ok=True)
    for p in photos.values():
        if not (DATA / "photos" / p["file"]).exists():
            urllib.request.urlretrieve(COCO + "val2017/" + p["file"], DATA / "photos" / p["file"])
    return photos


def detect(photos):
    """Boxes and scores of all found people. The result is saved, because this is the slow part."""
    file = DATA / "found_people.json"
    if not file.exists():
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
        model, found = fasterrcnn_mobilenet_v3_large_fpn(weights=weights).eval(), {}
        for i, (key, p) in enumerate(photos.items()):
            photo = cv2.imread(str(DATA / "photos" / p["file"]))
            with torch.no_grad():
                out = model([torch.from_numpy(photo[:, :, ::-1].copy()).permute(2, 0, 1).float() / 255])[0]
            keep = out["labels"] == PERSON
            found[key] = dict(boxes=out["boxes"][keep].round(decimals=1).tolist(), scores=[round(s, 3) for s in out["scores"][keep].tolist()], light=float(photo.mean()))
            if i % 100 == 0:
                print(i, "photos done", flush=True)
        file.write_text(json.dumps(found))
    return {int(k): v for k, v in json.loads(file.read_text()).items()}


def match(p, f):
    """The most confident box chooses first. It is right if it covers a person that is still free."""
    free, right, ignore = list(range(len(p["people"]))), [], []
    for box in f["boxes"]:                                      # they are already sorted by score
        best = max(free, key=lambda i: iou(box, p["people"][i]["box"]), default=None)
        if best is not None and iou(box, p["people"][best]["box"]) >= 0.5:
            free.remove(best)
            p["people"][best]["score"] = f["scores"][len(right)]
            right.append(best)
        else:
            right.append(None)
        inside = [max(0, min(box[2], c["box"][2]) - max(box[0], c["box"][0])) * max(0, min(box[3], c["box"][3]) - max(box[1], c["box"][1])) for c in p["crowds"]]
        ignore.append(right[-1] is None and any(a > 0.5 * (box[2] - box[0]) * (box[3] - box[1]) for a in inside))
    return right, ignore


if __name__ == "__main__":
    photos = load()
    found = detect(photos)
    correct, score, people = [], [], []
    for key, p in photos.items():
        right, ignore = match(p, found[key])
        correct += [r is not None for r, i in zip(right, ignore) if not i]
        score += [s for s, i in zip(found[key]["scores"], ignore) if not i]
        for q in p["people"]:
            people.append((q.get("score", 0.0), q["area"], len(p["people"]), found[key]["light"], q["box"][3] - q["box"][1]))
    correct, score, people = np.array(correct), np.array(score), np.array(people)
    sure = score > 0.5
    print(f"{len(photos)} photos, {len(people):,} people, {sure.sum():,} boxes with a score above 0.5")
    print(f"precision {100 * correct[sure].mean():.1f} %   recall {100 * (people[:, 0] > 0.5).mean():.1f} %   average precision {100 * average_precision(correct, score, len(people)):.1f} %")
    area, crowd, light = people[:, 1], people[:, 2], people[:, 3]
    for name, who in {"large people (more than 96 x 96 pixels)": area >= 96 ** 2, "middle": (area >= 32 ** 2) & (area < 96 ** 2), "small people (less than 32 x 32 pixels)": area < 32 ** 2,
                      "1 to 3 people in the photo": crowd <= 3, "4 to 9 people": (crowd > 3) & (crowd < 10), "10 or more people": crowd >= 10,
                      "bright photos": light >= 90, "dark photos": light < 90, "dark photos, only large people": (light < 90) & (area >= 96 ** 2), "bright photos, only large people": (light >= 90) & (area >= 96 ** 2)}.items():
        print(f"{name:42s} {who.sum():5,} people   found {100 * (people[who, 0] > 0.5).mean():5.1f} %")
