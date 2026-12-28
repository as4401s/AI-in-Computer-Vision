"""A bad start, and one correction in the middle of the film.

What it needs:   the same as highlighter.py
What to expect:  one click on the forklift marks only a plate. Three seconds later, one more click repairs it,
                 and the memory keeps the correction
"""
import numpy as np

from clips import DATA, frames
from highlighter import Highlighter


def bad_start(film, at):
    """One click in the first picture. In picture number `at`, a person sees the mistake and clicks once more."""
    pen = Highlighter(film)
    pen.names[1] = "one click"
    pen.processor.add_inputs_to_inference_session(pen.memory, frame_idx=0, obj_ids=1,
                                                  input_points=[[[[838., 415.]]]], input_labels=[[[1]]])
    before = [now[1] for _, now, _ in pen.follow()]
    fixed = pen.click(1, [800., 490.], True, at)[1]                          # the red part belongs to it, too
    after = {i: now[1] for i, now, _ in pen.follow(at)}
    return np.array(before), np.array([after.get(i, before[i]) for i in range(len(film))]), fixed


if __name__ == "__main__":
    film = frames("forklift", 4, 11, 4)
    before, after, fixed = bad_start(film, 12)
    for i in range(0, len(film), 4):
        print(f"{4 + i / 4:4.1f} s   without the correction {before[i].sum():7,} pixels   with it {after[i].sum():7,}")
    np.savez_compressed(DATA / "results/correct.npz", before=np.packbits(before, axis=-1), after=np.packbits(after, axis=-1))
