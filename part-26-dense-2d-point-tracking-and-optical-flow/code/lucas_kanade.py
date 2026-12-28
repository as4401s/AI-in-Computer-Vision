"""Lucas-Kanade from scratch: where has a small patch of the picture gone? (Lucas and Kanade, 1981)

What it needs:   numpy, opencv-python (only to read the film, to find corners, and to compare)
What to expect:  we follow 300 corners of the wet street into the next picture, and we compare our answer with OpenCV.
                 And we ask: on how many places of the picture does the patch have enough structure?

The rule: a point keeps its brightness when it moves. So  slope to the right * u + slope down * v + change = 0.
One pixel gives one line with two unknown numbers. So we ask all pixels of a patch, and take the best answer for all.
"""
import cv2
import numpy as np

from clips import frames


def smaller(picture):
    """Half the size: blur a little, then take every second pixel."""
    k = np.array([1, 4, 6, 4, 1]) / 16
    p = np.pad(picture, 2, mode="edge")
    p = sum(k[i] * p[:, i:p.shape[1] - 4 + i] for i in range(5))
    p = sum(k[i] * p[i:p.shape[0] - 4 + i] for i in range(5))
    return p[::2, ::2]


def read(picture, x, y):
    """The brightness between the pixels: the mean of the four neighbours, weighted by the distance."""
    h, w = picture.shape
    x, y = np.clip(x, 0, w - 1.001), np.clip(y, 0, h - 1.001)
    i, j = x.astype(int), y.astype(int)
    a, b = x - i, y - j
    return ((1 - a) * (1 - b) * picture[j, i] + a * (1 - b) * picture[j, i + 1]
            + (1 - a) * b * picture[j + 1, i] + a * b * picture[j + 1, i + 1])


def one_size(old, new, point, move, half=10, rounds=10):
    """Lucas-Kanade in one size of the picture. `move` is the first guess."""
    v, u = np.mgrid[-half:half + 1, -half:half + 1]
    x, y = point[0] + u, point[1] + v
    patch = read(old, x, y)
    Ix = (read(old, x + 1, y) - read(old, x - 1, y)) / 2                       # slope to the right
    Iy = (read(old, x, y + 1) - read(old, x, y - 1)) / 2                       # slope down
    A = np.array([[(Ix * Ix).sum(), (Ix * Iy).sum()], [(Ix * Iy).sum(), (Iy * Iy).sum()]])
    if np.linalg.eigvalsh(A)[0] < 1e-3 * patch.size * 255:                     # no structure: the aperture problem
        return None
    for _ in range(rounds):
        It = read(new, x + move[0], y + move[1]) - patch                       # what has changed?
        step = np.linalg.solve(A, -np.array([(Ix * It).sum(), (Iy * It).sum()]))
        move = move + step
        if np.abs(step).max() < .01:
            break
    return move


def follow(old, new, points, sizes=4):
    """From the smallest picture to the largest: a large movement is a small one in the small picture."""
    olds, news = [old.astype(float)], [new.astype(float)]
    for _ in range(sizes - 1):
        olds.append(smaller(olds[-1]))
        news.append(smaller(news[-1]))
    out = []
    for p in np.asarray(points, float):
        move = np.zeros(2)
        for k in range(sizes - 1, -1, -1):
            better = one_size(olds[k], news[k], p / 2 ** k, move)
            move = move if better is None else better
            if k:
                move = 2 * move                                                # the next picture is twice as large
        out.append(p + move if better is not None else [np.nan, np.nan])
    return np.array(out)


def structure(picture, half=10):
    """The smaller of the two numbers that tell how much structure a patch has (one for every pixel)."""
    return cv2.cornerMinEigenVal(picture, 2 * half + 1, 3)


if __name__ == "__main__":
    film = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in frames("street", 6, 6.5, 30)]
    old, new = film[0], film[3]
    corners = cv2.goodFeaturesToTrack(old, 300, .01, 12)[:, 0]
    ours = follow(old, new, corners)
    theirs, found, _ = cv2.calcOpticalFlowPyrLK(old, new, corners, None, winSize=(21, 21), maxLevel=3)
    ok = (found[:, 0] == 1) & np.isfinite(ours[:, 0])
    apart = np.linalg.norm(ours[ok] - theirs[ok], axis=1)
    print(f"{ok.sum()} corners, movement up to {np.linalg.norm(ours[ok] - corners[ok], axis=1).max():.0f} pixels")
    print(f"our answer and OpenCV: half of the corners are less than {np.median(apart):.3f} pixels apart, "
          f"{100 * (apart < .5).mean():.0f} percent less than half a pixel")

    film = [cv2.cvtColor(p, cv2.COLOR_BGR2GRAY) for p in frames("road", 7, 7.12, 60)]      # a car drives: large movements
    pair = film[0], film[6]
    corners = cv2.goodFeaturesToTrack(pair[0], 300, .01, 12)[:, 0]
    there, _, _ = cv2.calcOpticalFlowPyrLK(*pair, corners, None, winSize=(21, 21), maxLevel=5)
    back, _, _ = cv2.calcOpticalFlowPyrLK(*pair[::-1], there, None, winSize=(21, 21), maxLevel=5)
    sure = np.linalg.norm(back - corners, axis=1) < .5                         # there and back again: the same place
    far = sure & (np.linalg.norm(there - corners, axis=1) > 8)
    print(f"on the road, {far.sum()} corners move more than 8 pixels in a tenth of a second. How many do we find?")
    for sizes in (1, 2, 4, 5):
        right = np.linalg.norm(follow(*pair, corners[far], sizes=sizes) - there[far], axis=1) < 1
        print(f"   with {sizes} size{'s' if sizes > 1 else ' '}: {right.sum()}")
