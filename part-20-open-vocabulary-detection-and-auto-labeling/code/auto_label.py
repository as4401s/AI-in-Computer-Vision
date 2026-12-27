"""An auto-labeller: three detectors read a list of phrases, and only what at least two of them agree on becomes a label.

What it needs:   the packages of open_tools.py, and photos. A photo takes about 12 seconds on a small processor with two cores.
What to expect:  data/results/<name>_<detector>.json with all answers, and one text file with labels for every photo (YOLO format)
                 python auto_label.py                                        85 photos of COCO with things on a table
                 python auto_label.py my_folder "a cup" "a wooden spoon"     your photos and your words
"""
import json
import sys
import time
from pathlib import Path
import cv2
from consensus import agree
from open_tools import DATA, GroundingDINO, OWL, YOLOWorld

TABLE = ["a cup", "a bowl", "a bottle", "a spoon", "a fork", "a knife", "a banana", "an apple", "an orange"]
DETECTORS = (GroundingDINO, OWL, YOLOWorld)


def ask_all(kind, photos, phrases, file):
    """Ask one detector about all photos. The answers are stored again and again, so you can stop and go on later."""
    done = json.loads(file.read_text()) if file.exists() else {}
    todo, detector, start = [p for p in photos if p.name not in done], None, time.time()
    for k, p in enumerate(todo, 1):
        detector = detector or kind()
        done[p.name] = [[round(v, 1) for v in a[:4]] + [round(a[4], 3), a[5]] for a in detector(cv2.imread(str(p)), phrases)]
        if k % 10 == 0 or k == len(todo):
            file.write_text(json.dumps(done))
    print(f"{kind.name:15s} {len(photos)} photos, {(time.time() - start) / max(1, len(todo)):.2f} seconds for a new one", flush=True)
    return done


if __name__ == "__main__":
    if len(sys.argv) > 1:
        folder, phrases = Path(sys.argv[1]), sys.argv[2:]
    else:
        from get_table_photos import folder
        phrases = TABLE
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    answers = [ask_all(kind, photos, phrases, DATA / f"results/{folder.name}_{kind.__name__}.json") for kind in DETECTORS]

    out, boxes = DATA / "auto_labels" / folder.name, 0
    out.mkdir(parents=True, exist_ok=True)
    for p in photos:
        h, w = cv2.imread(str(p)).shape[:2]
        labels = agree([a[p.name] for a in answers], votes=2)
        boxes += len(labels)
        lines = [f"{n} {(x0 + x1) / 2 / w:.5f} {(y0 + y1) / 2 / h:.5f} {(x1 - x0) / w:.5f} {(y1 - y0) / h:.5f}" for x0, y0, x1, y1, s, n in labels]
        (out / p.name).with_suffix(".txt").write_text("\n".join(lines))
    print(f"{boxes:,} labels for {len(photos)} photos in {out.relative_to(DATA.parent)}")
