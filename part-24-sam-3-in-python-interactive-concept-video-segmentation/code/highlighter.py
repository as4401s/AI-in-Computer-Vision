"""A highlighter for films: type a word, click where it is wrong, and the marks follow through the film.

What it needs:   torch, transformers, numpy, opencv-python; about 850 MB of weights (Apache 2.0) and one clip
What to expect:  the forklift is found by its word, corrected with two clicks, and followed through a film of 23 seconds,
                 forwards and backwards; then we read from the masks when it drives and when it stands. About ten minutes
                 on two processor cores. Pictures and masks are in data/results

SAM 3 does all of this in one large network. Here, two small and free networks share the work:
Grounding DINO reads the word and gives a box, SAM 2.1 (tiny) turns boxes and clicks into masks and remembers them.
"""
import time

import cv2
import numpy as np
import torch
from transformers import (AutoProcessor, GroundingDinoForObjectDetection, Sam2VideoModel, Sam2VideoProcessor)

from clips import DATA, frames

torch.set_grad_enabled(False)
WORDS, MASKS = "IDEA-Research/grounding-dino-tiny", "facebook/sam2.1-hiera-tiny"
COLOURS = [(63, 210, 255), (160, 224, 92), (255, 213, 52), (255, 137, 176), (107, 107, 255), (90, 160, 255)]


class Highlighter:
    def __init__(self, film):
        """The film is a list of pictures (blue, green, red)."""
        self.film, self.names, self.finder = film, {}, None
        self.model = Sam2VideoModel.from_pretrained(MASKS).eval()
        self.processor = Sam2VideoProcessor.from_pretrained(MASKS)
        self.memory = self.processor.init_video_session(video=[p[:, :, ::-1].copy() for p in film], dtype=torch.float32)

    def find(self, words, at=0, sure=.35):
        """A word goes in, boxes come out, the best one first."""
        if self.finder is None:
            self.finder = GroundingDinoForObjectDetection.from_pretrained(WORDS).eval()
            self.reader = AutoProcessor.from_pretrained(WORDS)
        picture = self.film[at]
        x = self.reader(images=picture[:, :, ::-1].copy(), text=words, return_tensors="pt")
        out = self.reader.post_process_grounded_object_detection(
            self.finder(**x), x["input_ids"], threshold=sure, text_threshold=.25, target_sizes=[picture.shape[:2]])[0]
        order = out["scores"].argsort(descending=True)
        return out["boxes"][order].tolist(), out["scores"][order].tolist()

    def type(self, words, at=0, sure=.35):
        """Every box for the word gets a number and a mask."""
        boxes, _ = self.find(words, at, sure)
        numbers = [len(self.names) + 1 + i for i in range(len(boxes))]
        self.names.update({n: words for n in numbers})
        self.processor.add_inputs_to_inference_session(
            self.memory, frame_idx=at, obj_ids=numbers, input_boxes=[boxes])
        return self.look(at)

    def click(self, number, point, plus=True, at=0):
        """One more click on a thing: plus means this too, minus means not this."""
        self.memory.frames_tracked_per_obj.get(self.memory.obj_id_to_idx(number), {}).pop(at, None)     # a new note
        self.processor.add_inputs_to_inference_session(
            self.memory, frame_idx=at, obj_ids=number, input_points=[[[point]]],
            input_labels=[[[int(plus)]]], clear_old_inputs=False)        # the box and the older clicks stay
        return self.look(at)

    def look(self, at):
        """The masks of one picture: number -> mask."""
        out = self.model(inference_session=self.memory, frame_idx=at)
        return self.masks(out)

    def masks(self, out):
        maps = self.processor.post_process_masks([out.pred_masks], [self.film[0].shape[:2]], binarize=False)[0][:, 0]
        return {n: m.numpy() > 0 for n, m in zip(self.memory.obj_ids, maps)}

    def follow(self, start=0, back=False):
        """From here on, the memory does the work: picture after picture, forwards or backwards."""
        film = self.model.propagate_in_video_iterator(self.memory, start_frame_idx=start, reverse=back)
        for out in film:
            scores = out.object_score_logits.flatten().tolist()          # above zero: the thing is there
            yield out.frame_idx, self.masks(out), scores


def paint(picture, masks, clicks=()):
    """The picture with coloured masks, white edges, and the clicks."""
    out = picture.copy()
    for n, m in masks.items():
        out[m] = .5 * out[m] + .5 * np.array(COLOURS[(n - 1) % len(COLOURS)])
        edge, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, edge, -1, (255, 255, 255), 2)
    for (x, y), plus in clicks:
        cv2.circle(out, (int(x), int(y)), 11, (255, 255, 255), -1)
        cv2.circle(out, (int(x), int(y)), 8, (90, 200, 60) if plus else (60, 60, 230), -1)
    return out


def drives(masks, per_second, slow=12):
    """Is it driving? We look at the middle of the lower edge, and how far it moves in one second."""
    foot = []
    for m in masks:
        y, x = np.where(m)
        low = y > y.max() - 25
        foot.append((x[low].mean(), y.max()))
    foot, n = np.array(foot, float), per_second // 2
    speed = []
    for i in range(len(foot)):
        a, b = max(i - n, 0), min(i + n, len(foot) - 1)
        speed.append(np.hypot(*(foot[b] - foot[a])) / (b - a) * per_second)            # pixels per second
    return foot, np.array(speed) > slow


if __name__ == "__main__":
    (DATA / "results").mkdir(parents=True, exist_ok=True)
    film, start = frames("forklift", 0, 23, 4), 20                       # four pictures per second; we begin at 5.0 s
    pen = Highlighter(film)
    boxes, sure = pen.find("a forklift.", start)
    print("a forklift:", [round(v) for v in boxes[0]], f"score {sure[0]:.2f}")
    steps = [pen.type("a forklift.", start)[1]]
    clicks = [([897., 285.], True), ([688., 400.], True)]                # the post on the right, and the load
    for point, plus in clicks:
        steps.append(pen.click(1, point, plus, start)[1])
    for name, m in zip(("the word", "+ the post", "+ the load"), steps):
        print(f"{name:12s} {m.sum():7,} pixels")
    masks, begin = np.zeros((len(film),) + film[0].shape[:2], bool), time.time()
    for back in (False, True):
        for i, now, scores in pen.follow(start, back):
            masks[i] = now[1]
    print(f"{len(film)} pictures, {(time.time() - begin) / len(film):.1f} s per picture")
    foot, on = drives(masks, 4)
    print(f"it drives for {on.sum() / 4:.0f} seconds and stands for {(~on).sum() / 4:.0f} seconds")
    np.savez_compressed(DATA / "results/forklift.npz", steps=np.packbits(np.array(steps), axis=-1), foot=foot, drives=on,
                        masks=np.packbits(masks, axis=-1), box=boxes[0], sure=sure[0])
    for i in range(0, len(film), 12):
        cv2.imwrite(str(DATA / f"results/forklift_{i:03d}.jpg"), paint(film[i], {1: masks[i]}))
