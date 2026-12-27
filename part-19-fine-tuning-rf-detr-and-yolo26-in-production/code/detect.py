"""Ask both trained detectors about every photo of the validation and the two tests, and store the answers.

What it needs:   the two trainings (train_yolo.py and train_rfdetr.py)
What to expect:  data/results/yolo26n.json and rfdetr.json, with left, top, right, bottom, certainty and name for each answer
                 python detect.py yolo26n     only one of them (yolo26n, yolo26n_plain or rfdetr)
"""
import json
import sys
import time
import cv2
import numpy as np
from loco_tools import DATA
from get_photos import PARTS, file_name

RUNS = DATA.parent / "runs"


def yolo(name):
    from ultralytics import YOLO
    model = YOLO(RUNS / name / "weights/best.pt")

    def ask(photo):
        b = model.predict(photo, imgsz=640, conf=.001, max_det=300, verbose=False)[0].boxes
        return np.concatenate([b.xyxy.numpy(), b.conf.numpy()[:, None], b.cls.numpy()[:, None]], 1)
    return ask


def rfdetr(name):
    from rfdetr import RFDETRNano
    model = RFDETRNano(pretrain_weights=str(RUNS / name / "checkpoint_best_total.pth"))

    def ask(photo):
        d = model.predict(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), threshold=.001)
        return np.concatenate([d.xyxy, d.confidence[:, None], d.class_id[:, None]], 1)
    return ask


if __name__ == "__main__":
    split = json.loads((DATA / "split.json").read_text())
    (DATA / "results").mkdir(exist_ok=True)
    for name in sys.argv[1:] or ["yolo26n", "rfdetr"]:
        ask, out, seconds = (rfdetr if name.startswith("rfdetr") else yolo)(name), {}, []
        for part in ("val", "test_same", "test_new"):
            out[part] = []
            for p in split[part]:
                photo = cv2.imread(str(DATA / "loco/images" / PARTS[part] / file_name(p["path"])))
                start = time.time()
                answers = ask(photo)
                seconds.append(time.time() - start)
                answers = answers[np.argsort(-answers[:, 4])][:100]                    # the 100 surest ones
                out[part].append([[round(float(v), 1) for v in a[:4]] + [round(float(a[4]), 4), int(a[5])] for a in answers])
        (DATA / f"results/{name}.json").write_text(json.dumps(out))
        print(f"{name:14s} {len(seconds)} photos, {1000 * np.median(seconds):.0f} ms for each photo")
