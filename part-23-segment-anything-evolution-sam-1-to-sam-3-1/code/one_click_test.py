"""How good is one click? Photos of COCO, up to two things in every photo, and four ways to ask SAM 1.

What it needs:   the same as one_click.py, and the 100 photos of COCO val2017 with their panoptic masks
                 (panoptic_coco.py of part 21 fetches them)
What to expect:  the mean overlap (IoU) with the outlines of COCO; about fifteen minutes on two processor cores
"""
import json
import pathlib
import zipfile

import cv2
import numpy as np

from one_click import Scissors

COCO = pathlib.Path(__file__).resolve().parents[2] / "part-21-semantic-instance-panoptic-segmentation/data/coco"


def overlap(a, b):
    """Intersection over union."""
    return (a & b).sum() / (a | b).sum()


def things(limit=100):
    """Photo after photo, with the masks of two things: not too small, not cut by a crowd."""
    notes, store = json.load(open(COCO / "panoptic_val2017.json")), zipfile.ZipFile(COCO / "panoptic_val2017.zip")
    kinds = {c["id"]: c["isthing"] for c in notes["categories"]}
    for note in notes["annotations"]:
        photo = COCO / "photos" / note["file_name"].replace(".png", ".jpg")
        if not photo.exists() or limit == 0:
            continue
        png = np.frombuffer(store.read("panoptic_val2017/" + note["file_name"]), np.uint8)
        ids = cv2.imdecode(png, 1)[:, :, ::-1].astype(int) @ [1, 256, 65536]        # the number of a thing in three colours
        good = [s for s in note["segments_info"] if kinds[s["category_id"]] and not s["iscrowd"]
                and s["area"] > .01 * ids.size]
        if good:
            limit -= 1
            good = sorted(good, key=lambda s: -s["area"])
            yield cv2.imread(str(photo)), [ids == s["id"] for s in good[:2]]


if __name__ == "__main__":
    rows, photos = [], 0
    for photo, masks in things():
        scissors, photos = Scissors(photo), photos + 1
        for truth in masks:
            deep = cv2.distanceTransform(np.pad(truth, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
            y, x = np.unravel_index(deep.argmax(), deep.shape)           # the click: the deepest point inside
            ys, xs = np.where(truth)
            one, _ = scissors.ask([[float(x), float(y)]], [1], answers=1)
            three, scores = scissors.ask([[float(x), float(y)]], [1])
            boxed, _ = scissors.ask(box=[float(v) for v in (xs.min(), ys.min(), xs.max(), ys.max())], answers=1)
            fits = [overlap(m, truth) for m in three]
            rows.append((overlap(one[0], truth), fits[scores.argmax()], max(fits), overlap(boxed[0], truth)))
        if photos % 20 == 0:
            print(photos, "photos", np.mean(rows, 0).round(3), flush=True)
    print(f"{photos} photos, {len(rows)} things")
    for name, v in zip(("one click, one answer", "one click, the answer with the best score",
                        "one click, the best of the three answers", "a box"), np.mean(rows, 0)):
        print(f"   {name:42s} mean IoU {v:.2f}")
