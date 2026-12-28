"""SAM 2 follows a car through a film, while a woman walks in front of it: with a memory, and without one.

What it needs:   torch, transformers, numpy, opencv-python; 156 MB of weights (Apache 2.0) and one clip in the first run
What to expect:  where the mask is in every picture, and the score "is it there at all?"

With the memory: SAM 2.1 as it is. Without: the same network, but it sees every picture for the first time. The only
hint is a click in the middle of the last mask. That is how people did it before.
"""
import numpy as np
import torch
from transformers import Sam2Model, Sam2Processor, Sam2VideoModel, Sam2VideoProcessor

from clips import DATA, frames

NAME = "facebook/sam2.1-hiera-tiny"
torch.set_grad_enabled(False)


def with_memory(film, clicks):
    """One click per thing in the first picture. Then the network goes through the film on its own."""
    model = Sam2VideoModel.from_pretrained(NAME).eval()
    processor = Sam2VideoProcessor.from_pretrained(NAME)
    session = processor.init_video_session(video=[p[:, :, ::-1].copy() for p in film], dtype=torch.float32)
    numbers = list(range(1, len(clicks) + 1))                        # every thing gets a number
    processor.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=numbers,
                                              input_points=[[[c] for c in clicks]],
                                              input_labels=[[[1] for _ in clicks]])
    masks, scores = [], []
    for out in model.propagate_in_video_iterator(session, start_frame_idx=0):
        maps = processor.post_process_masks([out.pred_masks], [film[0].shape[:2]], binarize=False)[0]
        masks.append(maps[:, 0].numpy() > 0)
        scores.append(out.object_score_logits.flatten().tolist())    # above zero: it is there
    return np.array(masks), np.array(scores)


def without_memory(film, click):
    """Every picture is new. The next click is the middle of the last mask."""
    model, processor = Sam2Model.from_pretrained(NAME).eval(), Sam2Processor.from_pretrained(NAME)
    masks = []
    for picture in film:
        x = processor(picture[:, :, ::-1].copy(), input_points=[[[click]]], input_labels=[[[1]]], return_tensors="pt")
        out = model(**x)
        maps = processor.post_process_masks(out.pred_masks, x["original_sizes"])[0][0]
        mask = maps[out.iou_scores[0, 0].argmax()].numpy()
        masks.append(mask)
        if mask.any():
            y, x = np.where(mask)
            click = [float(np.median(x)), float(np.median(y))]
    return np.array(masks)


if __name__ == "__main__":
    film = frames("street", 7.8, 15.8, 10)
    car = [860.0, 380.0]
    ours, scores = with_memory(film, [car])
    plain = without_memory(film, car)
    np.savez_compressed(DATA / "results/car.npz", memory=np.packbits(ours[:, 0], axis=-1),
                        plain=np.packbits(plain, axis=-1), scores=scores)
    for i in range(0, len(film), 5):
        there = "there " if scores[i, 0] > 0 else "hidden"
        print(f"{i / 10:4.1f} s   score {scores[i, 0]:6.1f} {there}   memory {ours[i, 0].sum():7,} pixels   "
              f"no memory {plain[i].sum():7,} pixels")
