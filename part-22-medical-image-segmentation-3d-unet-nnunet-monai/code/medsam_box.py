"""MedSAM: draw a box around an organ in one slice, and get its outline.

What it needs:   torch, transformers, monai, numpy, opencv-python; 375 MB of weights in the first run (Apache 2.0),
                 and the CT scan of whole_body.py
What to expect:  Dice for four organs, with a tight box and with a loose box, and pictures in data/results
"""
import cv2
import numpy as np
import torch
from monai import transforms as T
from transformers import SamModel, SamProcessor

from whole_body import DATA

NAME = "wanglab/medsam-vit-base"
ORGANS = ["liver", "spleen", "urinary_bladder", "kidney_left"]
torch.set_grad_enabled(False)


def window(ct, low=-160, high=240):
    """The usual grey window for soft tissue: everything below is black, everything above is white."""
    return (np.clip((ct - low) / (high - low), 0, 1) * 255).astype(np.uint8)


def ask(model, processor, picture, box):
    """The picture and one box go in, a mask comes out. MedSAM learned from pictures between 0 and 1, so no other scaling."""
    x = processor(np.stack([picture] * 3, -1), input_boxes=[[box]], return_tensors="pt", do_normalize=False)
    out = model(**x, multimask_output=False)
    masks = processor.image_processor.post_process_masks(out.pred_masks.sigmoid(), x["original_sizes"],
                                                         x["reshaped_input_sizes"], binarize=False)
    return masks[0][0, 0].numpy() > .5


def dice(a, b):
    """Two times the shared part, divided by both parts together."""
    return 2 * (a & b).sum() / (a.sum() + b.sum())


if __name__ == "__main__":
    model, processor = SamModel.from_pretrained(NAME).eval(), SamProcessor.from_pretrained(NAME)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters")
    load = T.Compose([T.LoadImage(ensure_channel_first=True), T.Orientation("LPS", labels=None)])
    ct = load(DATA / "s1404/ct.nii.gz")[0].numpy()
    for organ in ORGANS:
        truth = load(DATA / f"s1404/segmentations/{organ}.nii.gz")[0].numpy() > 0
        z = int(truth.sum((0, 1)).argmax())                  # the slice where the organ is largest
        picture, t = window(ct[:, :, z]).T, truth[:, :, z].T
        ys, xs = np.where(t)
        tight = [int(xs.min()) - 3, int(ys.min()) - 3, int(xs.max()) + 3, int(ys.max()) + 3]
        loose = [tight[0] - 25, tight[1] - 25, tight[2] + 25, tight[3] + 25]
        big = cv2.resize(picture, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        row = []
        for what, box in (("tight", tight), ("loose", loose)):
            m = ask(model, processor, big, [4 * v for v in box])[2::4, 2::4]
            row.append(dice(m, t))
            show = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
            for mask, colour in ((t, (255, 255, 255)), (m, (80, 220, 90))):
                lines, _ = cv2.findContours(cv2.resize(mask.astype(np.uint8), None, fx=4, fy=4), 0, 2)
                cv2.drawContours(show, lines, -1, colour, 4)
            cv2.rectangle(show, [4 * v for v in box[:2]], [4 * v for v in box[2:]], (60, 200, 255), 4)
            cv2.imwrite(str(DATA / f"results/medsam_{organ}_{what}.jpg"), show)
        print(f"   {organ:15s} slice {z}: Dice {row[0]:.3f} with a tight box, {row[1]:.3f} with a loose box")
