"""Fetch the 800 photos of our split and write the labels in the two formats that the training tools want.

What it needs:   numpy, opencv-python, the internet (about 110 MB, some minutes)
What to expect:  data/loco with photos and labels: text files for YOLO26, and one json file per part for RF-DETR
"""
import json
from loco_tools import DATA, NAMES, open_photos

PARTS = {"train": "train", "val": "valid", "test_same": "test", "test_new": "test_new"}       # our name -> folder name


def file_name(path):
    return path.removeprefix("dataset/").replace("/", "_").replace(",", ".")


if __name__ == "__main__":
    split, box, home = json.loads((DATA / "split.json").read_text()), open_photos(), DATA / "loco"
    for part, folder in PARTS.items():
        coco = dict(images=[], annotations=[], categories=[dict(id=n, name=name, supercategory="") for n, name in enumerate(NAMES)])
        for sub in ("images", "labels"):
            (home / sub / folder).mkdir(parents=True, exist_ok=True)
        for k, p in enumerate(split[part]):
            name, (w, h) = file_name(p["path"]), p["size"]
            photo = home / "images" / folder / name
            if not photo.exists():
                photo.write_bytes(box.read(p["path"]))
            # YOLO26: one line per object, number of the name, centre, width and height as parts of the photo
            lines = [f"{n} {(x0 + x1) / 2 / w:.5f} {(y0 + y1) / 2 / h:.5f} {(x1 - x0) / w:.5f} {(y1 - y0) / h:.5f}"
                     for n, (x0, y0, x1, y1) in zip(p["names"], p["boxes"])]
            (home / "labels" / folder / name).with_suffix(".txt").write_text("\n".join(lines))
            # RF-DETR: the COCO format, left, top, width and height in pixels
            coco["images"].append(dict(id=k, file_name=name, width=w, height=h))
            coco["annotations"] += [dict(id=0, image_id=k, category_id=n, iscrowd=0, area=(x1 - x0) * (y1 - y0), bbox=[x0, y0, x1 - x0, y1 - y0])
                                    for n, (x0, y0, x1, y1) in zip(p["names"], p["boxes"])]
        for i, a in enumerate(coco["annotations"]):
            a["id"] = i
        (home / "images" / folder / "_annotations.coco.json").write_text(json.dumps(coco))
        print(f"{part:10s} {len(split[part]):4d} photos, {len(coco['annotations']):6,} boxes")
    lines = [f"path: {home}", "train: images/train", "val: images/valid", "test: images/test", "names:"] + [f"  {n}: {name}" for n, name in enumerate(NAMES)]
    (home / "loco.yaml").write_text("\n".join(lines))
