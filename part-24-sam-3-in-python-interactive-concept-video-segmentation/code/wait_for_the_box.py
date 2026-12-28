"""A robot at a packing machine: when is the box completely there, and when does it stand still?

What it needs:   the same as highlighter.py, and the clip "gripper"
What to expect:  the word "a cardboard box." finds the box at 4.0 seconds; the mask is followed backwards and forwards.
                 As long as the middle of the mask moves, the robot waits. When it stands still, and no part of it is cut off
                 by the edge of the picture, the robot may take it
"""
import numpy as np

from clips import DATA, frames
from highlighter import Highlighter

RATE, SLOW = 5, 25                                             # pictures per second; pixels per second


def middle(mask):
    """The middle of a mask: there, a robot would take the box."""
    y, x = np.where(mask)
    return (x.mean(), y.mean()) if len(x) else (np.nan, np.nan)


def report(masks, scores):
    """Every picture: how fast does the middle move, and what should the robot do?"""
    spot = np.array([middle(m) for m in masks])
    speed = np.r_[np.nan, np.hypot(*np.diff(spot, axis=0).T) * RATE]                       # pixels per second
    for i, m in enumerate(masks):
        cut = m[:, :2].any() or m[:, -2:].any() or m[:2].any() or m[-2:].any()             # at the edge of the picture
        word = "no box" if not m.any() else "take it" if speed[i] < SLOW and not cut else "wait"
        print(f"{i / RATE:4.1f} s   score {scores[i]:5.1f}   {m.sum():7,} pixels   {speed[i]:6.0f} pixels/s   {word}")
    return spot, speed


if __name__ == "__main__":
    film, start = frames("gripper", 0, 8, RATE), 4 * RATE
    pen = Highlighter(film)
    boxes, sure = pen.find("a cardboard box.", start)
    print("boxes at 4.0 s:", [[round(v) for v in b] for b in boxes], [round(s, 2) for s in sure])
    pen.names[1] = "a cardboard box."
    pen.processor.add_inputs_to_inference_session(pen.memory, frame_idx=start, obj_ids=1, input_boxes=[[boxes[0]]])
    pen.look(start)
    masks, scores = np.zeros((len(film),) + film[0].shape[:2], bool), np.zeros(len(film))
    for back in (False, True):
        for i, now, score in pen.follow(start, back):
            masks[i], scores[i] = now[1] & (score[0] > 0), score[0]
    spot, speed = report(masks, scores)
    np.savez_compressed(DATA / "results/box.npz", masks=np.packbits(masks, axis=-1), scores=scores, spot=spot, speed=speed,
                        boxes=boxes, sure=sure)
