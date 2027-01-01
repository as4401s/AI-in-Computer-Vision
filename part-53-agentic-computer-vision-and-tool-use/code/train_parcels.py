"""
Teach the detector two new words: "parcel" and "label"   (Video 53)

What it does:  RF-DETR nano knows 80 things, for example donut, cup and suitcase, but no parcels. So we show it pictures of
               shelves. The pictures come from a 3D program, so the computer knows exactly where every parcel stands.
What it needs: torch, transformers, pillow, numpy, and a folder with pictures (train000.jpg) and their truth (train000.json).
Run:           python train_parcels.py FOLDER out_folder
What you see:  the error gets smaller, and at the end a folder with the new weights. About one hour without a graphics card.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from transformers import RfDetrConfig, RfDetrForObjectDetection, RfDetrImageProcessor

NAME = os.environ.get("RFDETR", "Roboflow/rf-detr-nano")
SIZE, BATCH, STEPS, RATE = 384, 6, int(os.environ.get("STEPS", 600)), 1e-4
GROUPS = 3          # in the original training, 13 groups of 300 queries learn at the same time. On a small computer, 3 are enough


def one_picture(name, dice):
    """A random part of a picture, 384 x 384, and the boxes in it (centre, width and height, from 0 to 1)."""
    photo = Image.open(name).convert("RGB")
    truth = json.load(open(name[:-3] + "json"))["truth"]
    W, H = photo.size
    w = W * dice.uniform(.35, 1.)
    h = min(H, w * dice.uniform(.5, 1.1))
    x, y = dice.uniform(0, W - w), dice.uniform(0, H - h)
    boxes, words = [], []
    for parcel in truth:
        for word, key in enumerate(("box", "lab")):
            a = np.array(parcel[key]) * [W, H, W, H] - [x, y, x, y]
            b = np.clip(a, 0, [w, h, w, h])
            whole, seen = (a[2] - a[0]) * (a[3] - a[1]), max(0, b[2] - b[0]) * max(0, b[3] - b[1])
            if seen > .35 * whole and seen > 40:                # we only ask for things that we can really see
                b = b / [w, h, w, h]
                boxes.append([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])
                words.append(word)
    part = photo.crop((int(x), int(y), int(x + w), int(y + h))).resize((SIZE, SIZE), Image.BILINEAR)
    p = np.asarray(part).astype(np.float32) / 255
    p = np.clip((p * dice.uniform(.6, 1.3, 3) + dice.normal(0, .03)) + dice.normal(0, dice.uniform(0, .03), p.shape), 0, 1)
    if dice.random() < .5:                                      # the mirror picture, too
        p = p[:, ::-1]
        boxes = [[1 - b[0], *b[1:]] for b in boxes]
    return p.astype(np.float32), {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4), "class_labels": torch.tensor(words, dtype=torch.long)}


def main(folder, out):
    names = sorted(glob.glob(folder + "/train*.jpg"))
    dice = np.random.default_rng(0)
    torch.manual_seed(0)
    torch.set_num_threads(int(os.environ.get("THREADS", os.cpu_count())))
    processor = RfDetrImageProcessor.from_pretrained(NAME)
    whole = RfDetrForObjectDetection.from_pretrained(NAME)
    plan = RfDetrConfig.from_pretrained(NAME, id2label={0: "parcel", 1: "label"}, label2id={"parcel": 0, "label": 1}, group_detr=GROUPS)
    net = RfDetrForObjectDetection.from_pretrained(NAME, config=plan, ignore_mismatched_sizes=True)
    with torch.no_grad():                                       # the questions ("queries") that it has already learned
        for a, b in ((net.model.query_feat, whole.model.query_feat), (net.model.reference_point_embed, whole.model.reference_point_embed)):
            a.weight.copy_(b.weight[:len(a.weight)])
    del whole
    for n, p in net.named_parameters():                         # the eyes stay as they are, only the rest learns
        p.requires_grad = "backbone.backbone" not in n
        if "class_embed" in n and "bias" in n:                  # in the beginning: "there's nothing here", almost everywhere
            torch.nn.init.constant_(p, -4.6)
    learn = [p for p in net.parameters() if p.requires_grad]
    print(len(names), "pictures,", f"{sum(p.numel() for p in learn):,} of {sum(p.numel() for p in net.parameters()):,} numbers learn")
    step_maker = torch.optim.AdamW(learn, lr=RATE, weight_decay=1e-4)
    speed = torch.optim.lr_scheduler.OneCycleLR(step_maker, RATE, total_steps=STEPS, pct_start=.1)
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in (processor.image_mean, processor.image_std))
    net.train()
    t0, errors = time.time(), []
    for step in range(STEPS):
        P = [one_picture(names[int(dice.integers(len(names)))], dice) for _ in range(BATCH)]
        x = (torch.from_numpy(np.stack([p for p, _ in P])).permute(0, 3, 1, 2) - mean) / std
        loss = net(pixel_values=x, labels=[t for _, t in P]).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learn, .1)
        step_maker.step()
        step_maker.zero_grad()
        speed.step()
        errors.append(loss.item())
        if step % 20 == 19:
            print(f"step {step + 1}: error {np.mean(errors[-20:]):.2f}, {(time.time() - t0) / (step + 1):.1f} seconds per step", flush=True)
    net.eval().save_pretrained(out)
    processor.save_pretrained(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
