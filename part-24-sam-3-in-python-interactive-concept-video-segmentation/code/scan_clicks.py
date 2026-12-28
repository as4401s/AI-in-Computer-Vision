"""Clicks on a CT scan: in video 23, one click on the liver was not enough. How many clicks does an organ need?

What it needs:   torch, transformers, monai, numpy, opencv-python, and the CT scan of part 22 (run its whole_body.py once)
What to expect:  the Dice score after every click of the automatic clicker, for five organs in one slice;
                 then the liver is followed through the body, slice after slice, from the mask of one slice

These networks learned from normal photos. They are not made for a diagnosis; a doctor checks every outline.
"""
import pathlib

import cv2
import numpy as np
import torch
from monai import transforms as T
from transformers import Sam2VideoModel, Sam2VideoProcessor

from clicker import NAME, Pen, next_click, session

SCAN = pathlib.Path(__file__).resolve().parents[2] / "part-22-medical-image-segmentation-3d-unet-nnunet-monai/data/s1404"
OUT = pathlib.Path(__file__).resolve().parent.parent / "data/results"


def dice(a, b):
    """Two times the shared part, divided by both parts together."""
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def big(area):
    """Four times larger, and turned so that we look at it like a doctor."""
    return cv2.resize(area.T, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC if area.dtype == np.uint8 else 0)


def follow(film, notes):
    """The finished masks of some slices go in, and SAM 2 goes through all slices, forwards and backwards."""
    model, processor = Sam2VideoModel.from_pretrained(NAME).eval(), Sam2VideoProcessor.from_pretrained(NAME)
    masks = np.zeros((len(film),) + film[0].shape[:2], bool)
    memory = processor.init_video_session(video=film, dtype=torch.float32)
    for at, mask in notes.items():
        processor.add_inputs_to_inference_session(memory, frame_idx=at, obj_ids=1, input_masks=mask)
        model(inference_session=memory, frame_idx=at)
    first = min(notes)
    for back in (False, True):
        for out in model.propagate_in_video_iterator(memory, start_frame_idx=first, reverse=back):
            m = processor.post_process_masks([out.pred_masks], [film[0].shape[:2]], binarize=False)[0]
            masks[out.frame_idx] = m[0, 0].numpy() > 0
    return masks


if __name__ == "__main__":
    load = T.Compose([T.LoadImage(ensure_channel_first=True), T.Orientation("LPS", labels=None)])
    ct = load(SCAN / "ct.nii.gz")[0].numpy()
    grey = (np.clip((ct + 160) / 400, 0, 1) * 255).astype(np.uint8)                     # the window for soft tissue
    keep = {}
    for organ in ("liver", "spleen", "kidney_left", "kidney_right", "stomach"):
        truth = load(SCAN / f"segmentations/{organ}.nii.gz")[0].numpy() > 0
        z = int(truth.sum((0, 1)).argmax())                                             # the slice where it is largest
        slice_, t = np.stack([big(grey[:, :, z])] * 3, -1), big(truth[:, :, z].astype(np.float32)) > .5
        masks, points, signs = session(Pen(slice_), t, 8)
        print(f"{organ:13s} slice {z}: " + "  ".join(f"{dice(m, t):.2f}" for m in masks), flush=True)
        keep[organ], keep[organ + "_clicks"] = np.packbits(masks, axis=-1), np.array([p + [s] for p, s in zip(points, signs)])
        if organ == "liver":
            low, high = np.where(truth.any((0, 1)))[0][[0, -1]]
            slices = list(range(low, high + 1, 4))                                      # every fourth slice, 6 mm
            start = min(range(len(slices)), key=lambda i: abs(slices[i] - z))
            film = [np.stack([big(grey[:, :, s])] * 3, -1) for s in slices]
            true3 = np.stack([big(truth[:, :, s].astype(np.float32)) > .5 for s in slices])
            m, points, signs = session(Pen(film[start]), true3[start], 5)
            notes = {start: m[-1]}
            for again in range(3):
                masks3 = follow(film, notes)
                each = [dice(a, b) for a, b in zip(masks3, true3)]
                print(f"   the liver in {len(slices)} slices, clicks in {len(notes)} slice(s): Dice in 3D {dice(masks3, true3):.3f}, "
                      f"worst slice {min(each):.2f}", flush=True)
                keep[f"liver3_{again}"], keep[f"each_{again}"] = np.packbits(masks3, axis=-1), each
                area = true3.sum((1, 2))                                        # the tiny slices at both ends don't count
                worst = int(np.argmin(np.where(area > .1 * area.max(), each, 1)))       # here, the doctor clicks again
                m, points, signs = session(Pen(film[worst]), true3[worst], 5)
                notes[worst] = m[-1]
            keep["slices"], keep["notes"] = slices, np.array(sorted(notes))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "scan_clicks.npz", **keep)
