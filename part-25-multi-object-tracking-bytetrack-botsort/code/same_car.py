"""The silver car goes behind the woman with number 3 and comes back with number 14. Do the looks tell us that it is the same car?

What it needs:   detect.py was run for "street"; looks.py
What to expect:  how similar the car after the woman is to every car before her (cosine similarity, 1 = the same look)
"""
import numpy as np

from clips import DATA, frames
from detect import JOBS
from looks import Looks
from tracker import Tracker


def follow(rows, pictures):
    """ByteTrack on the stored boxes. Gives back number -> {picture: box}."""
    tracker, out = Tracker(), {}
    for i in range(pictures):
        now = rows[rows[:, 0] == i]
        for n, box, weak in tracker.step(now[:, 1:5], now[:, 5]):
            if not weak:
                out.setdefault(n, {})[i] = box
    return out


def look_of(see, film, track, some):
    """The mean look of a few pictures of one track."""
    q = np.mean([see(film[i], [track[i]])[0] for i in some], 0)
    return q / np.linalg.norm(q)


if __name__ == "__main__":
    data = np.load(DATA / "results/street.npz")
    film, tracks, see = frames("street", *JOBS["street"][:3]), follow(data["rows"], int(data["pictures"])), Looks()
    before = {n: [i for i in t if i < 172][-60:-20:8] for n, t in tracks.items()}
    before = {n: some for n, some in before.items() if len(some) >= 5}
    after = [i for i in tracks[14] if i > 215][:40:8]
    new = look_of(see, film, tracks[14], after)
    print("the car after the woman (number 14) compared with the cars before her:")
    for n, some in before.items():
        old = look_of(see, film, tracks[n], some)
        print(f"   number {n:2d}: {new @ old:.2f}", flush=True)
