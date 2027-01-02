"""watch.py : layer 1. What is in every photo, and where exactly?

What it needs:   torch, transformers, pillow, numpy. OWLv2 (finds things by their name) and SAM 2.1 (cuts them out)
                 are downloaded at the first start, about 750 MB, both Apache 2.0.
What to expect:  about 15 seconds for every photo on a small computer, and a file NAME.seen.npz next to every photo

  python watch.py ../data/table1
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Owlv2ForObjectDetection, Sam2Model, Sam2Processor

FINDER, CUTTER = "google/owlv2-base-patch16-ensemble", "facebook/sam2.1-hiera-tiny"
# the words that we look for. Some of these things are never on the table: a good system must not find them
WORDS = ["cardboard box", "blue crate", "green mug", "white mug", "alarm clock", "toy dinosaur", "red flower pot", "toy fire truck",
         "toy squirrel", "toy cactus", "flashlight", "brass bell", "blue bowl", "toy bear", "toy helicopter", "toy excavator",
         "pencil case", "hammer", "scissors", "banana", "laptop", "bottle", "book", "robot arm"]
SURE = 0.20                                                            # how sure must the finder be?


class Watcher:
    def __init__(self, finder=FINDER, cutter=CUTTER, words=WORDS):
        self.words = words
        self.fp, self.find_net = AutoProcessor.from_pretrained(finder), Owlv2ForObjectDetection.from_pretrained(finder).eval()
        self.cp, self.cut_net = Sam2Processor.from_pretrained(cutter), Sam2Model.from_pretrained(cutter).eval()

    @torch.inference_mode()
    def find(self, photo, sure=SURE):
        """A box for everything that fits one of the words: [word number, how sure, x0, y0, x1, y1]"""
        x = self.fp(text=[["a photo of a " + w for w in self.words]], images=photo, return_tensors="pt")
        side = max(photo.size)                                         # the finder works with a square picture
        r = self.fp.post_process_grounded_object_detection(self.find_net(**x), threshold=sure, target_sizes=torch.tensor([[side, side]]))[0]
        found = sorted(([int(l), float(s), *map(float, b)] for l, s, b in zip(r["labels"], r["scores"], r["boxes"])), key=lambda f: -f[1])
        keep = []
        for f in found:                                                # two boxes on the same thing? keep the surer one
            if all(overlap(f[2:], k[2:]) < 0.6 for k in keep):
                keep.append(f)
        return keep

    @torch.inference_mode()
    def cut(self, photo, boxes):
        """The exact outline of the thing in every box: one picture of yes and no for each."""
        x = self.cp(images=photo, input_boxes=[[b for b in boxes]], return_tensors="pt")
        out = self.cut_net(**x, multimask_output=False)
        return self.cp.post_process_masks(out.pred_masks, x["original_sizes"])[0][:, 0].numpy() > 0


def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    area = lambda c: (c[2] - c[0]) * (c[3] - c[1])
    return 0 if w <= 0 or h <= 0 else w * h / (area(a) + area(b) - w * h)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    own = folder / "words.txt"                                         # your own list of words, one in every line
    watcher, start = Watcher(words=own.read_text().split("\n")[:-1] if own.exists() else WORDS), time.time()
    for file in sorted(folder.glob("*.jpg")):
        store = file.with_suffix(".seen.npz")
        if store.exists():                                             # you can stop and go on later
            continue
        photo = Image.open(file).convert("RGB")
        found = watcher.find(photo)
        cut = np.packbits(watcher.cut(photo, [f[2:] for f in found]), -1) if found else np.zeros((0, photo.height, 1), np.uint8)
        np.savez_compressed(store, found=np.array(found).reshape(-1, 6), cut=cut, words=watcher.words)
        print(f"{file.stem}  {time.time() - start:4.0f} s  " + ", ".join(f"{watcher.words[int(f[0])]} {f[1]:.2f}" for f in found), flush=True)
