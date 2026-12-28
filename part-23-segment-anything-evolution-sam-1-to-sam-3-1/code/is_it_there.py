"""Is it there at all? In the middle of the street film, we cut in one second of a completely different film.

What it needs:   the same as video_memory.py
What to expect:  the score of SAM 2 for every picture: above zero, the car is there; below zero, the mask stays empty
"""
import numpy as np

from clips import DATA, frames
from video_memory import with_memory

if __name__ == "__main__":
    before, other, after = frames("street", 7.8, 9.8, 5), frames("parcels", 7, 8.2, 5), frames("street", 9.8, 11.4, 5)
    masks, scores = with_memory(before + other + after, [[860., 380.]])
    for i, (mask, score) in enumerate(zip(masks[:, 0], scores[:, 0])):
        which = "parcels" if len(before) <= i < len(before) + len(other) else "street "
        print(f"picture {i:2d} {which}   score {score:6.1f}   {mask.sum():6,} pixels")
    np.savez_compressed(DATA / "results/there.npz", masks=np.packbits(masks[:, 0], axis=-1), scores=scores[:, 0])
