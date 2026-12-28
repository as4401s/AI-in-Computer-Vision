"""One thing, two things, sixteen things: how much time does a follower need when every thing has its own memory?

What it needs:   the same as highlighter.py, and the clip with the shelves
What to expect:  seconds per picture for 1, 2, 4, 8 and 16 things. The look at the picture is shared,
                 but the memory is asked again for every thing. This is the part that the buckets of SAM 3.1 save
"""
import time

import numpy as np

from clips import frames
from highlighter import Highlighter


def seconds(film, things):
    """Follow so many things through the film. The first two pictures only warm up."""
    pen = Highlighter(film)
    places = [[[80. + 290 * (i % 5), 90. + 170 * (i // 5)]] for i in range(things)]        # points on a grid
    pen.processor.add_inputs_to_inference_session(pen.memory, frame_idx=0, obj_ids=list(range(1, things + 1)),
                                                  input_points=[places], input_labels=[[[1]] * things])
    clock = [time.time()]
    for _ in pen.follow():
        clock.append(time.time())
    return np.median(np.diff(clock)[2:])


if __name__ == "__main__":
    film = frames("aisle", 0, 1.4, 5)
    counts = [1, 2, 4, 8, 16]
    needs = [seconds(film, n) for n in counts]
    for n, s in zip(counts, needs):
        print(f"{n:3d} things: {s:5.2f} seconds per picture")
    each, look = np.polyfit(counts, needs, 1)                      # a straight line through the five points
    print(f"the look at the picture: {look:.2f} s, and {each:.2f} s for every thing")
    print(f"so 16 things need {needs[-1] / needs[0]:.1f} times as long as one")
