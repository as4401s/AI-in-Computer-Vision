"""Fine-tune YOLO26 Nano on 300 warehouse photos.

What it needs:   ultralytics (tested with version 8.4.254), and the photos from get_photos.py
What to expect:  20 rounds. On a normal processor one round takes about 3 minutes, on a graphics card a few seconds.
                 The best weights are stored in runs/yolo26n/weights/best.pt
                 python train_yolo.py plain     the same training without mosaic and the other changes of the photos
"""
import sys
from ultralytics import YOLO
from loco_tools import DATA

RUNS = DATA.parent / "runs"

if __name__ == "__main__":
    plain = "plain" in sys.argv
    off = dict(mosaic=0, mixup=0, scale=0, translate=0, fliplr=0, hsv_h=0, hsv_s=0, hsv_v=0) if plain else {}
    name = "yolo26n_plain" if plain else "yolo26n"
    model = YOLO("yolo26n.pt")                                 # starts with what it has learned on COCO
    model.train(data=DATA / "loco/loco.yaml", epochs=20, close_mosaic=5, imgsz=640, batch=8, nbs=16,
                seed=0, workers=2, project=RUNS, name=name, exist_ok=True, plots=False, **off)
