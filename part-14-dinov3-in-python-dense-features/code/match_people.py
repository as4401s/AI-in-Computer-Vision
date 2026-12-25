"""How often is the match right? Zero-shot keypoint transfer between people, measured.

What it does : 1. takes people from the 857 photos of COCO val2017 with the licence CC BY 2.0. Volunteers marked their nose, elbows, knees and so on
               2. takes the patch under a keypoint of person A, and finds the most similar patch on person B. No training at all
               3. a match is right if it lies within one tenth of the size of person B. We do this for several layers of the network
What it needs: torch, timm, numpy, opencv-python. Downloads the keypoints (241 MB) and 857 photos (138 MB). About 5 minutes
Run          : python code/match_people.py
"""
import io
import json
import urllib.request
import zipfile

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from dense import DATA, layers_of, load

COCO = "https://s3.amazonaws.com/images.cocodataset.org/"
NAMES = "nose,left eye,right eye,left ear,right ear,left shoulder,right shoulder,left elbow,right elbow,left wrist,right wrist,left hip,right hip,left knee,right knee,left ankle,right ankle".split(",")
MIRROR = [NAMES.index(n.replace("left", "?").replace("right", "left").replace("?", "right")) for n in NAMES]
LAYERS = {"layer 3": (2,), "layer 6": (5,), "layer 9": (8,), "layer 11": (10,), "layer 12, the last": (11,), "6, 9, 11 and 12 together": (5, 8, 10, 11)}


def people(least=12, smallest=160):
    """Square cut-outs of large people with at least 12 visible keypoints, and the places of the keypoints in the cut-out."""
    file = DATA / "person_keypoints_val2017.json"
    if not file.exists():
        packed = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(COCO + "annotations/annotations_trainval2017.zip").read()))
        file.write_bytes(packed.read("annotations/person_keypoints_val2017.json"))
    labels, out = json.loads(file.read_text()), []
    photos = {p["id"]: p["file_name"] for p in labels["images"] if p["license"] == 4}
    (DATA / "photos").mkdir(exist_ok=True)
    for a in labels["annotations"]:
        if a["image_id"] not in photos or a["iscrowd"] or max(a["bbox"][2:]) < smallest:
            continue
        points = np.array(a["keypoints"], float).reshape(17, 3)
        if (points[:, 2] == 2).sum() < least:
            continue
        name = photos[a["image_id"]]
        if not (DATA / "photos" / name).exists():
            urllib.request.urlretrieve(COCO + "val2017/" + name, DATA / "photos" / name)
        photo, (x, y, w, h) = cv2.imread(str(DATA / "photos" / name)), a["bbox"]
        size = int(max(w, h) * 1.15)
        left, top = int(x + w / 2 - size / 2), int(y + h / 2 - size / 2)
        big = cv2.copyMakeBorder(photo, size, size, size, size, cv2.BORDER_REPLICATE)
        places = (points[:, :2] - [left, top]) / size
        out.append(dict(file=name, photo=big[top + size:top + 2 * size, left + size:left + 2 * size], places=places, seen=points[:, 2] == 2, scale=max(w, h) / size))
    return out


if __name__ == "__main__":
    model, everybody = load(), people()
    pairs = [(i, (i + k) % len(everybody)) for k in (1, 2, 3) for i in range(len(everybody))]
    print(f"{len(everybody)} people, {len(pairs)} pairs")
    used = (2, 5, 8, 10, 11)
    every = [dict(zip(used, [m.half() for m in layers_of(model, p["photo"], used)])) for p in everybody]
    side, table = model.side, {}
    for name, layers in LAYERS.items():
        right = swapped = total = 0
        per = np.zeros((17, 2))
        for i, j in pairs:
            a, b = everybody[i], everybody[j]
            one, two = [F.normalize(torch.cat([every[k][l].float() for l in layers], -1), dim=-1) for k in (i, j)]
            both = np.where(a["seen"] & b["seen"])[0]
            cells = np.clip((a["places"][both] * side).astype(int), 0, side - 1)
            s = torch.einsum("kd,yxd->kyx", one[cells[:, 1], cells[:, 0]], two)
            best = s.flatten(1).argmax(1).numpy()
            found = np.stack([(best % side + 0.5) / side, (best // side + 0.5) / side], 1)
            limit = 0.1 * b["scale"]
            ok = np.linalg.norm(found - b["places"][both], axis=1) < limit
            other = np.array([MIRROR[k] != k and b["seen"][MIRROR[k]] and np.linalg.norm(f - b["places"][MIRROR[k]]) < limit for k, f in zip(both, found)])
            right, swapped, total = right + ok.sum(), swapped + (other & ~ok).sum(), total + len(both)
            per[both, 0] += ok
            per[both, 1] += 1
        table[name] = per
        print(f"{name:<26} right {100 * right / total:4.1f} %   left and right mixed up {100 * swapped / total:4.1f} %   of {total:,} keypoints")
    per = table["layer 12, the last"]
    print("the last layer, point by point:", ", ".join(f"{n} {100 * a / b:.0f}" for n, (a, b) in zip(NAMES, per)))
    guess = [np.linalg.norm(everybody[i]["places"][k] - everybody[j]["places"][k]) < 0.1 * everybody[j]["scale"] for i, j in pairs for k in np.where(everybody[i]["seen"] & everybody[j]["seen"])[0]]
    print(f"for comparison, without looking, always the same place in the cut-out: {100 * np.mean(guess):.1f} %")
