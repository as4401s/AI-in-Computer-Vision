"""Words in, masks out: the idea of SAM 3 with two small, free networks.

What it needs:   torch, transformers, numpy, opencv-python; about 850 MB of weights (Apache 2.0) and one clip
What to expect:  how many parcels are found and followed, and a small film with coloured masks in data/results

SAM 3 has a finder and a follower. Here, the finder is Grounding DINO: it gets words and gives boxes (video 20).
The follower is SAM 2: it turns a box into a mask, and follows it with a memory.
"""
import time

import cv2
import numpy as np
import torch
from transformers import (AutoProcessor, GroundingDinoForObjectDetection, Sam2VideoModel, Sam2VideoProcessor)

from clips import DATA, frames
from one_click import COLOURS, paint

torch.set_grad_enabled(False)


def finder(words, sure=.35):
    """Gives back a function: picture in, boxes out."""
    name = "IDEA-Research/grounding-dino-tiny"
    processor, model = AutoProcessor.from_pretrained(name), GroundingDinoForObjectDetection.from_pretrained(name).eval()

    def find(picture):
        x = processor(images=picture[:, :, ::-1].copy(), text=words, return_tensors="pt")
        out = processor.post_process_grounded_object_detection(model(**x), x["input_ids"], threshold=sure,
                                                               text_threshold=.25, target_sizes=[picture.shape[:2]])[0]
        order = out["scores"].argsort(descending=True)
        boxes = []
        for box in out["boxes"][order].numpy():              # no two boxes for the same thing
            if all(overlap(box, b) < .6 for b in boxes) and np.prod(box[2:] - box[:2]) < .2 * picture[:, :, 0].size:
                boxes.append(box)
        return boxes
    return find


def overlap(a, b):
    """Intersection over union of two boxes."""
    w, h = np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])
    both = max(w, 0) * max(h, 0)
    return both / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - both)


def around(mask):
    """The box around a mask."""
    y, x = np.where(mask)
    return np.array([x.min(), y.min(), x.max(), y.max()], float)


def follow(film, find, every=5):
    """In every fifth picture: look for things. A box without a mask is a new thing, and gets its own number."""
    name = "facebook/sam2.1-hiera-tiny"
    model, processor = Sam2VideoModel.from_pretrained(name).eval(), Sam2VideoProcessor.from_pretrained(name)
    session = processor.init_video_session(video=[p[:, :, ::-1].copy() for p in film], dtype=torch.float32)
    size, known, history = film[0].shape[:2], 0, []
    for i, picture in enumerate(film):
        now = {}
        if known:
            out = model(inference_session=session, frame_idx=i)
            maps = processor.post_process_masks([out.pred_masks], [size], binarize=False)[0][:, 0].numpy()
            now = {n: m > 0 for n, m, s in zip(session.obj_ids, maps, out.object_score_logits.flatten()) if s > 0}
        if i % every == 0:
            new = [b for b in find(picture) if all(overlap(b, around(m)) < .4 for m in now.values() if m.any())]
            if new:
                numbers = list(range(known + 1, known + len(new) + 1))
                known += len(new)
                processor.add_inputs_to_inference_session(session, frame_idx=i, obj_ids=numbers,
                                                          input_boxes=[[[float(v) for v in box] for box in new]])
                out = model(inference_session=session, frame_idx=i)
                maps = processor.post_process_masks([out.pred_masks], [size], binarize=False)[0][:, 0].numpy()
                now = {n: m > 0 for n, m in zip(session.obj_ids, maps)}
        history.append(now)
        print(f"picture {i:3d}: {len(now)} parcels, {known} so far", flush=True)
    return history, known


if __name__ == "__main__":
    film = frames("parcels", 5, 13, 5)
    for words in ("a cardboard box.", "a package."):         # the word is important: always test several
        print(f"{words:18s} {len(finder(words)(film[0]))} things in the first picture")
    start = time.time()
    history, known = follow(film, finder("a package."))
    print(f"{len(film)} pictures, {known} parcels, {time.time() - start:.0f} s")
    numbers = range(1, known + 1)
    empty = np.zeros(film[0].shape[:2], bool)
    stack = np.array([[now.get(n, empty) for n in numbers] for now in history])
    np.savez_compressed(DATA / "results/parcels.npz", masks=np.packbits(stack, axis=-1))
    out = cv2.VideoWriter(str(DATA / "results/parcels.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 5, (1280, 720))
    for picture, masks in zip(film, stack):
        out.write(paint(picture, masks))
    out.release()
