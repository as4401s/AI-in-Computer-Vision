"""Panoptic quality on real photos: two sizes of EoMT on 100 photos of COCO, compared with the masks of people.

What it needs:   torch, transformers, numpy, opencv-python; 50 MB of masks, 16 MB of photos and 470 MB of weights
What to expect:  PQ, SQ and RQ for all names, for things and for stuff
"""
import io
import json
import pathlib
import subprocess
import sys
import zipfile

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, EomtForUniversalSegmentation

DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "coco"
ROOT = "https://s3.amazonaws.com/images.cocodataset.org/"
torch.set_grad_enabled(False)


def fetch(url, path):
    """Fetches a file, only once."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sL", "--fail", "-o", str(path), url], check=True)
    return path


def number(png):
    """COCO stores the number of a part in the three colours of a PNG file."""
    a = cv2.imdecode(np.frombuffer(png, np.uint8), 1)[..., ::-1].astype(int)
    return a[..., 0] + 256 * a[..., 1] + 65536 * a[..., 2]


def compare(truth, real, answer, found, table):
    """One photo: matches parts with the same name, and adds them to the table: name -> [sum of IoU, right, extra, missed]."""
    blank = truth == 0
    for name in {s["category_id"] for s in real} | {n for _, n in found}:
        row = table.setdefault(name, [0, 0, 0, 0])
        ours = {i for i, n in found if n == name}
        theirs = [s for s in real if s["category_id"] == name]
        for s in theirs:
            t = truth == s["id"]
            for i in list(ours):
                a = (answer == i) & ~blank                      # places that people left empty do not count
                iou = (a & t).sum() / max((a | t).sum(), 1)
                if iou > .5 and not s["iscrowd"]:
                    row[0] += iou
                    row[1] += 1
                    ours.discard(i)
                    break
            else:
                row[3] += not s["iscrowd"]
        crowd = np.isin(truth, [s["id"] for s in theirs if s["iscrowd"]]) | blank
        row[2] += sum(1 for i in ours if crowd[answer == i].mean() <= .5)


def summary(table, names):
    """PQ, SQ and RQ for every name, and then the mean over the names."""
    rows = []
    for n in names:
        if n in table and sum(table[n][1:]):
            s, tp, fp, fn = table[n]
            rows.append((s / max(tp, 1), tp / (tp + fp / 2 + fn / 2)))
    sq, rq = np.array(rows).T
    return 100 * (sq * rq).mean(), 100 * sq[rq > 0].mean(), 100 * rq.mean(), len(rows)


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    whole = fetch(ROOT + "annotations/panoptic_annotations_trainval2017.zip", DATA / "panoptic.zip") \
        if not (DATA / "panoptic_val2017.json").exists() else None
    if whole:
        box = zipfile.ZipFile(whole)
        for f in ("panoptic_val2017.json", "panoptic_val2017.zip"):
            (DATA / f).write_bytes(box.read("annotations/" + f))
    book = json.load(open(DATA / "panoptic_val2017.json"))
    masks = zipfile.ZipFile(DATA / "panoptic_val2017.zip")
    kinds = {c["id"]: c for c in book["categories"]}
    order = sorted(kinds)                                        # the networks count the 133 names from 0
    nets = {"EoMT small": "tue-mps/coco_panoptic_eomt_small_640_2x", "EoMT base": "tue-mps/coco_panoptic_eomt_base_640_2x"}
    for title, name in nets.items():
        net, prepare, table = EomtForUniversalSegmentation.from_pretrained(name).eval(), AutoImageProcessor.from_pretrained(name), {}
        for a in book["annotations"][:count]:
            photo = cv2.imread(str(fetch(ROOT + "val2017/" + a["file_name"].replace("png", "jpg"),
                                         DATA / "photos" / a["file_name"].replace("png", "jpg"))))[..., ::-1].copy()
            x = prepare(photo, return_tensors="pt")
            out = net(pixel_values=x["pixel_values"])
            r = prepare.post_process_panoptic_segmentation(out, target_sizes=[photo.shape[:2]])[0]
            answer = r["segmentation"].numpy().astype(int) + 1
            found = [(s["id"] + 1, order[s["label_id"]]) for s in r["segments_info"]]
            compare(number(masks.read("panoptic_val2017/" + a["file_name"])), a["segments_info"], answer, found, table)
        print(f"{title}, {sum(p.numel() for p in net.parameters()):,} parameters, {count} photos")
        things = [i for i in kinds if kinds[i]["isthing"]]
        stuff = [i for i in kinds if not kinds[i]["isthing"]]
        for word, group in (("all names", order), ("things", things), ("stuff", stuff)):
            q, sq, rq, n = summary(table, group)
            print(f"   {word:10s} PQ {q:4.1f}   SQ {sq:4.1f}   RQ {rq:4.1f}   ({n} names)")
