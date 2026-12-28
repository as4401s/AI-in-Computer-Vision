"""A CT scan is like a film: slice after slice. We click on a kidney in one slice, and SAM 2 follows it through the body.

What it needs:   torch, transformers, monai, numpy, opencv-python, and the CT scan of part 22 (run its whole_body.py once)
What to expect:  Dice for SAM 1 with a click and with a box in one slice, then Dice of SAM 2 for a whole organ in 3D

These networks learned from normal photos. They are not made for a diagnosis; a doctor checks every outline.
"""
import pathlib
import sys

import cv2
import numpy as np
import torch
from monai import transforms as T
from transformers import Sam2VideoModel, Sam2VideoProcessor

from clips import DATA
from one_click import Scissors
from video_memory import NAME

torch.set_grad_enabled(False)
SCAN = pathlib.Path(__file__).resolve().parents[2] / "part-22-medical-image-segmentation-3d-unet-nnunet-monai/data/s1404"


def dice(a, b):
    """Two times the shared part, divided by both parts together."""
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def middle(mask):
    """A place deep inside the thing: there the way to the edge is the longest."""
    way = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(way.argmax(), way.shape)
    return [float(x), float(y)]


def follow(film, start, click):
    """One click in one slice. Then up through the body, and down."""
    model, processor = Sam2VideoModel.from_pretrained(NAME).eval(), Sam2VideoProcessor.from_pretrained(NAME)
    masks = np.zeros((len(film),) + film[0].shape[:2], bool)
    for back in (False, True):
        session = processor.init_video_session(video=film, dtype=torch.float32)
        processor.add_inputs_to_inference_session(session, frame_idx=start, obj_ids=1, input_points=[[[click]]],
                                                  input_labels=[[[1]]])
        for out in model.propagate_in_video_iterator(session, start_frame_idx=start, reverse=back):
            m = processor.post_process_masks([out.pred_masks], [film[0].shape[:2]], binarize=False)[0]
            masks[out.frame_idx] = m[0, 0].numpy() > 0
    return masks


if __name__ == "__main__":
    load = T.Compose([T.LoadImage(ensure_channel_first=True), T.Orientation("LPS", labels=None)])
    ct = load(SCAN / "ct.nii.gz")[0].numpy()
    grey = (np.clip((ct + 160) / 400, 0, 1) * 255).astype(np.uint8)                     # the window for soft tissue
    keep = {}
    for organ in sys.argv[1:] or ["kidney_left", "kidney_right", "spleen", "liver"]:
        truth = load(SCAN / f"segmentations/{organ}.nii.gz")[0].numpy() > 0
        z = int(truth.sum((0, 1)).argmax())                                             # the slice where it is largest
        big = np.stack([cv2.resize(grey[:, :, z].T, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)] * 3, -1)
        t = cv2.resize(truth[:, :, z].T.astype(np.uint8), None, fx=4, fy=4) > 0
        cutter = Scissors(big)                                                          # it looks once at this slice
        x, y = middle(t)
        masks, scores = cutter.ask(points=[[x, y]], signs=[1])
        ys, xs = np.where(t)
        box = [int(xs.min()) - 12, int(ys.min()) - 12, int(xs.max()) + 12, int(ys.max()) + 12]
        boxed, _ = cutter.ask(box=box)
        one = "  ".join(f"{dice(m, t):.2f} ({s:.2f})" for m, s in zip(masks, scores))
        print(f"{organ:13s} slice {z}: one click, three answers: {one}   box {dice(boxed[0], t):.2f}", flush=True)
        keep[organ + "_2d"], keep[organ + "_box"] = np.packbits(masks, axis=-1), np.packbits(boxed[0], axis=-1)
        if organ.startswith("kidney"):                                                  # and now the whole organ
            low, high = np.where(truth.any((0, 1)))[0][[0, -1]]
            slices = list(range(max(low - 8, 0), min(high + 9, ct.shape[2]), 2))        # every second slice, 3 mm
            start = min(range(len(slices)), key=lambda i: abs(slices[i] - z))
            film = [np.stack([cv2.resize(grey[:, :, s].T, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)] * 3, -1)
                    for s in slices]
            click = [4 * v for v in middle(truth[:, :, slices[start]].T)]
            masks3 = follow(film, start, click)
            true3 = np.stack([cv2.resize(truth[:, :, s].T.astype(np.uint8), None, fx=4, fy=4) > 0 for s in slices])
            print(f"{organ:13s} one click, {len(slices)} slices: Dice in 3D {dice(masks3, true3):.3f}", flush=True)
            keep[organ + "_3d"], keep[organ + "_slices"], keep[organ + "_click"] = np.packbits(masks3, axis=-1), slices, click
    np.savez_compressed(DATA / "results/scan.npz", **keep)
