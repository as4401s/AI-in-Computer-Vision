"""Fine-tune RF-DETR Nano on the same 300 warehouse photos.

What it needs:   pip install "rfdetr[train]" (tested with version 1.14.1), and the photos from get_photos.py
What to expect:  8 rounds. On a normal processor one round takes about 8 minutes, on a graphics card a few seconds.
                 The best weights are stored in runs/rfdetr/checkpoint_best_total.pth
"""
from rfdetr import RFDETRNano
from loco_tools import DATA

RUNS = DATA.parent / "runs"

if __name__ == "__main__":
    model = RFDETRNano()                                       # starts with what it has learned on COCO
    model.train(dataset_dir=str(DATA / "loco/images"), output_dir=str(RUNS / "rfdetr"), epochs=8,
                batch_size=4, grad_accum_steps=1, multi_scale=False, num_workers=0,
                checkpoint_interval=100, tensorboard=False)
