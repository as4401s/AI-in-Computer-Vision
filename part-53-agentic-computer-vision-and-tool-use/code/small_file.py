"""
Only what has changed: a small file for our parcel detector   (Video 53)

What it does:  the trained detector has 110 MB. But its eyes are still the ones of RF-DETR nano. So we keep only the layers that have
               learned something, in half precision. That makes 11 MB, and tools.py puts both halves together again.
Run:           python small_file.py out_folder ../data/parcels.safetensors
"""
import sys

from safetensors.torch import save_file
from transformers import RfDetrForObjectDetection


def main(folder, name):
    everything = RfDetrForObjectDetection.from_pretrained(folder).state_dict()
    learned = {k: v.half().contiguous().clone() for k, v in everything.items() if "backbone.backbone" not in k and v.is_floating_point()}
    save_file(learned, name)
    print(f"{len(learned)} of {len(everything)} parts, {sum(v.numel() for v in learned.values()):,} numbers")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
