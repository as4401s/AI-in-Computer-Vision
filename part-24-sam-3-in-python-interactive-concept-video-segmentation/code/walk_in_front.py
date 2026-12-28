"""Somebody walks right in front of the camera, and the forklift is completely hidden. Does the memory find it again?

What it needs:   the same as highlighter.py, and both clips
What to expect:  first, SAM 2 cuts a walking woman out of the street film. We paste her into the warehouse film, large and
                 a little out of focus, like somebody close to the camera. Then the tool follows the forklift:
                 the size of its mask and the score "is it there?", picture after picture

This is a test that we made ourselves: both films are real, but they were not filmed together.
"""
import cv2
import numpy as np

from clips import DATA, frames
from highlighter import Highlighter

RATE = 10                                                      # pictures per second
PATH = [(0, 1750), (8, 950), (19, 900), (28, -700)]            # picture number, and where the middle of her head is


def cut_out(film):
    """One click on the jacket: SAM 2 gives us the woman without the street."""
    pen = Highlighter(film)
    pen.names[1] = "a woman"
    pen.processor.add_inputs_to_inference_session(pen.memory, frame_idx=0, obj_ids=1,
                                                  input_points=[[[[640., 215.], [625., 60.], [700., 200.]]]],
                                                  input_labels=[[[1, 1, 1]]])
    return [now[1] for _, now, _ in pen.follow()]


def paste(picture, person, mask, scale, middle, top):
    """Puts the person into the picture: larger, softer, and moved to a new place."""
    high, wide = picture.shape[:2]
    y, x = np.where(mask)
    head = x[y < y.min() + .22 * (y.max() - y.min())].mean()
    move = np.float32([[scale, 0, middle - scale * head], [0, scale, top - scale * y.min()]])
    mask = cv2.erode(mask.astype(np.float32), np.ones((5, 5)))                                    # without the bright rim
    soft = cv2.GaussianBlur(cv2.warpAffine(mask, move, (wide, high)), (0, 0), 4)[..., None]
    big = cv2.GaussianBlur(cv2.warpAffine(person, move, (wide, high), borderMode=cv2.BORDER_REPLICATE), (0, 0), 3)
    return (picture * (1 - soft) + big * soft).astype(np.uint8), soft[..., 0] > .5


def scene():
    """The warehouse film, with a woman who stops in front of the camera for one second. And where she hides something."""
    street = frames("street", 12.0, 13.6, RATE)
    women = cut_out(street)
    film, hidden = frames("forklift", 10, 15, RATE), []
    for i in range(len(film)):
        k, cover = i - 10, np.zeros(film[0].shape[:2], bool)   # after one second, she comes into the picture
        if PATH[0][0] <= k <= PATH[-1][0]:
            j = [*range(15), *range(13, 0, -1)][k % 28]        # her steps, forwards and backwards
            scale = 3.2 * np.sqrt(women[0].sum() / women[j].sum())             # she walks away from us: make her larger
            film[i], cover = paste(film[i], street[j], women[j], scale, np.interp(k, *zip(*PATH)), 30)
        hidden.append(cover)
    return film, hidden, women


if __name__ == "__main__":
    film, hidden, women = scene()
    pen = Highlighter(film)
    pen.type("a forklift.", 0)
    masks, scores = [], []
    for i, now, score in pen.follow():
        masks.append(now[1])
        scores.append(score[0])
        there = "there " if score[0] > 0 else "hidden"
        print(f"{i / RATE:4.1f} s   score {score[0]:5.1f} {there} {now[1].sum():7,} pixels", flush=True)
    np.savez_compressed(DATA / "results/walk.npz", masks=np.packbits(masks, axis=-1), scores=scores,
                        women=np.packbits(women, axis=-1), hidden=np.packbits(hidden, axis=-1))
