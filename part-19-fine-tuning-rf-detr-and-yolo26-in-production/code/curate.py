"""Look at a dataset before the training: blurred photos, twins, and a fair split.

What it needs:   numpy, opencv-python. It reads all 5,097 photos, so download the zip file first and set LOCO_ZIP
                 (the result is already stored in data/split.json, so the training scripts run without this step)
What to expect:  how many photos are blurred or twins, what a random split would do, and the photos for training and testing
"""
import json
import cv2
import numpy as np
from loco_tools import DATA, NAMES, labels, open_photos, picture

BLURRED, TWIN = 200, .4                                        # our two limits, chosen by looking at examples


def seconds(path):
    """The time of a photo. It is the name of its file, in seconds or in milliseconds."""
    t = float(path.rsplit("/", 1)[1][:-4].replace(",", "."))
    while t > 3e9:
        t /= 1000
    return t


def look(raw):
    """Sharpness (high = many clear edges), and a fingerprint: the photo as 16 x 12 grey values with mean 0 and spread 1."""
    grey = cv2.cvtColor(picture(raw), cv2.COLOR_BGR2GRAY)
    small = cv2.resize(grey, (480, 480 * grey.shape[0] // grey.shape[1]), interpolation=cv2.INTER_AREA)
    tiny = cv2.resize(grey, (16, 12), interpolation=cv2.INTER_AREA).astype(np.float32)
    return cv2.Laplacian(small, cv2.CV_64F).var(), ((tiny - tiny.mean()) / (tiny.std() + 1e-6)).ravel()


def twins(photos, prints):
    """Pairs of photos from the same camera that look nearly the same, taken at most 15 seconds apart."""
    order, pairs = sorted(range(len(photos)), key=lambda k: (photos[k]["path"].rsplit("/", 1)[0], seconds(photos[k]["path"]))), []
    for n, a in enumerate(order):
        for b in order[n + 1:n + 40]:
            same = photos[a]["path"].rsplit("/", 1)[0] == photos[b]["path"].rsplit("/", 1)[0]
            if not same or seconds(photos[b]["path"]) - seconds(photos[a]["path"]) > 15:
                break
            if np.sqrt(((prints[a] - prints[b]) ** 2).mean()) < TWIN:
                pairs.append((a, b))
    return pairs


def stratified(photos, pool, sizes, seed=0):
    """Divide the pool into parts of the given sizes. The rarest names are handed out first, so every part gets its share."""
    rng, pool = np.random.default_rng(seed), list(pool)
    has = np.array([[(photos[k]["names"] == n).any() for n in range(len(NAMES))] for k in range(len(photos))])
    share = np.array(sizes) / len(pool)
    want = share[:, None] * has[pool].sum(0)[None]             # so many photos with every name each part should have
    room, parts = np.array(sizes, float), [[] for _ in sizes]
    left = set(pool)
    for name in np.argsort(has[pool].sum(0)):                  # start with the rarest name
        for k in rng.permutation([k for k in left if has[k][name]]):
            free = np.nonzero(room > 0)[0]
            best = free[np.argmax(want[free, name])]           # the part that misses it most
            if want[best, name] < .5:
                break
            parts[best].append(int(k))
            left.discard(k)
            want[best] -= has[k]
            room[best] -= 1
    for k in rng.permutation(sorted(left)):                    # the rest, where there is still room
        if room.sum() <= 0:
            break
        best = int(np.argmax(room))
        parts[best].append(int(k))
        room[best] -= 1
    return parts


if __name__ == "__main__":
    photos, box = labels(), open_photos()
    sharp, prints = map(np.array, zip(*(look(box.read(p["path"])) for p in photos)))
    pairs = twins(photos, prints)
    print(f"{len(photos):,} photos, {int((sharp < BLURRED).sum())} of them are too dark or blurred, and there are {len(pairs)} pairs of twins")

    # what would a random split do?
    rng = np.random.default_rng(0)
    test = set(rng.permutation(len(photos))[:len(photos) // 5].tolist())
    leak = {a if a in test else b for a, b in pairs if (a in test) != (b in test)}
    print(f"random split, 20 percent for the test: {len(leak)} of {len(test)} test photos have a twin in the training")

    gone = {b for a, b in pairs} | set(np.nonzero(sharp < BLURRED)[0].tolist())
    keep = [k for k in range(len(photos)) if k not in gone]
    print(f"after cleaning: {len(keep):,} photos")
    old, new = [k for k in keep if photos[k]["warehouse"] != 3], [k for k in keep if photos[k]["warehouse"] == 3]
    train, val, same = stratified(photos, old, (300, 100, 200))
    fresh, = stratified(photos, new, (200,))
    parts = dict(train=train, val=val, test_same=same, test_new=fresh)
    print(f"{'':10s} photos  warehouses  " + "  ".join(f"{n:>18s}" for n in NAMES))
    for part, ks in parts.items():
        count = [sum(bool((photos[k]["names"] == n).any()) for k in ks) for n in range(len(NAMES))]
        print(f"{part:10s} {len(ks):6d}  {'+'.join(map(str, sorted({photos[k]['warehouse'] for k in ks}))):10s}  " + "  ".join(f"{c:18d}" for c in count))
    split = {part: [dict(path=photos[k]["path"], size=photos[k]["size"], names=photos[k]["names"].tolist(),
                         boxes=photos[k]["boxes"].round().astype(int).tolist()) for k in sorted(ks)] for part, ks in parts.items()}
    (DATA / "split.json").write_text(json.dumps(split, separators=(",", ":")))
