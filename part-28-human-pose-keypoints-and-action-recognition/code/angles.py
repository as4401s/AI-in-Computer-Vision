"""From points to answers: the angle of a knee, the angle of a back, and a simple rule for a fall.

What it needs:   numpy, and the stick figures that pose.py has saved (python pose.py gait, van, dancer)
What to expect:  how far both knees bend while a man walks with a prosthetic leg; how far a worker bends his back;
                 and how often a simple rule for a fall shouts, although nobody falls. None of this is a medical measurement
"""
import pathlib

import numpy as np

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "data/results"
SHOULDER, HIP, KNEE, ANKLE = (5, 6), (11, 12), (13, 14), (15, 16)                             # left, right


def largest(name):
    """The largest person in every picture: points [picture, 17, x and y] and how sure [picture, 17]."""
    z = np.load(RESULTS / f"{name}.npz")
    R, n = z["people"], int(z["people"][:, 0].max()) + 1
    P, S = np.full((n, 17, 2), np.nan), np.zeros((n, 17))
    for i in range(n):
        here = R[R[:, 0] == i]
        if len(here):
            row = here[((here[:, 3] - here[:, 1]) * (here[:, 4] - here[:, 2])).argmax()][5:].reshape(17, 3)
            P[i], S[i] = row[:, :2], row[:, 2]
    return P, S, float(z["per_second"])


def angle(a, middle, b):
    """The angle at `middle`, in degrees. A straight leg has 180."""
    u, v = a - middle, b - middle
    return np.degrees(np.arccos(np.clip((u * v).sum(-1) / np.linalg.norm(u, axis=-1) / np.linalg.norm(v, axis=-1), -1, 1)))


def back(P):
    """How far is the line from the hips to the shoulders away from upright? 0 = upright, 90 = flat."""
    up = P[:, SHOULDER].mean(1) - P[:, HIP].mean(1)
    return np.degrees(np.arctan2(np.abs(up[:, 0]), -up[:, 1]))


def fall(P, per_second, drop=.35, tilt=50, seconds=1.):
    """Two questions: within one second, do the hips drop by a third of a leg? And is the back far away from upright?"""
    leg = np.nanmedian(np.linalg.norm(P[:, HIP].mean(1) - P[:, ANKLE].mean(1), axis=1))
    y, n, quick = P[:, HIP].mean(1)[:, 1], round(seconds * per_second), np.zeros(len(P), bool)
    for i in range(n, len(P)):
        quick[i] = y[i] - np.nanmin(y[i - n:i]) > drop * leg
    return quick, quick & (back(P) > tilt)


if __name__ == "__main__":
    P, S, per_second = largest("gait")
    for side, name in ((0, "left"), (1, "right")):
        k = angle(P[:, HIP[side]], P[:, KNEE[side]], P[:, ANKLE[side]])[S[:, KNEE[side]] > .5]
        print(f"walking, {name} knee: between {np.percentile(k, 5):.0f} and {np.percentile(k, 95):.0f} degrees")
    for name in ("van",):
        P, S, per_second = largest(name)
        ok = S[:, [5, 6, 11, 12]].min(1) > .5
        b = back(P)[ok]
        print(f"{name}: the back is up to {np.percentile(b, 98):.0f} degrees away from upright; more than 45 degrees in {100 * (b > 45).mean():.0f} % of the time")
    P, S, per_second = largest("dancer")
    quick, both = fall(P, per_second)
    times = lambda x: int((np.diff(np.r_[0, x.astype(int)]) == 1).sum())
    print(f"dancer, {len(P) / per_second:.0f} seconds, nobody falls: with only the first question, the rule shouts {times(quick)} times; "
          f"with both questions, {times(both)} times (his back is at most {np.nanmax(back(P)):.0f} degrees away from upright)")
