"""Do doctors agree? The same small spots in the lung, outlined by four radiologists each.

What it needs:   numpy, opencv-python; 9 MB of outlines are fetched in the first run
                 (LIDC-IDRI, S. Armato and others, The Cancer Imaging Archive, CC BY 3.0)
What to expect:  how many spots were outlined by all four, and the Dice score between two doctors
"""
import collections
import itertools
import pathlib
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import cv2
import numpy as np

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
URL = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip"
NS = "{http://www.nih.gov}"


def outlines(root):
    """For each doctor a list of spots; every spot is {slice: [corners of the outline, ...]}."""
    doctors = []
    for session in root.iter(NS + "readingSession"):
        spots = []
        for spot in session.iter(NS + "unblindedReadNodule"):
            rings = collections.defaultdict(list)
            for roi in spot.iter(NS + "roi"):
                corners = [(int(e.find(NS + "xCoord").text), int(e.find(NS + "yCoord").text))
                           for e in roi.iter(NS + "edgeMap")]
                if len(corners) > 2:                         # one single point means: smaller than 3 mm
                    inside = roi.find(NS + "inclusion").text.strip().upper() == "TRUE"
                    rings[float(roi.find(NS + "imageZposition").text)].append((np.array(corners), inside))
            if rings:
                spots.append(dict(rings))
        doctors.append(spots)
    return doctors


def fill(rings, corner, size):
    """Paints the outline of one slice. The line itself lies just outside of the spot."""
    m = np.zeros((size[1], size[0]), np.uint8)
    for corners, inside in rings:
        line = [(corners - corner).astype(np.int32)]
        cv2.fillPoly(m, line, 1 if inside else 0)
        cv2.polylines(m, line, True, 0 if inside else 1)
    return m > 0


def middle(spot):
    """The centre of a spot: x, y and the slice."""
    pts = np.concatenate([np.c_[c, np.full(len(c), z)] for z, r in spot.items() for c, _ in r])
    return pts.mean(0)


def dice_of_pairs(spots):
    """Dice between every two doctors, over all slices together."""
    every = np.concatenate([c for s in spots for r in s.values() for c, _ in r])
    corner, size = every.min(0) - 1, np.ptp(every, 0) + 3
    zs = sorted({z for s in spots for z in s})
    masks = [np.stack([fill(s.get(z, []), corner, size) for z in zs]) for s in spots]
    return [2 * (a & b).sum() / max((a.sum() + b.sum()), 1) for a, b in itertools.combinations(masks, 2)], masks, corner, zs


def same_spots(doctors):
    """Spots that all four doctors have outlined at the same place."""
    for spot in doctors[0]:
        c, group = middle(spot), [spot]
        for other in doctors[1:]:
            near = [s for s in other if np.linalg.norm(middle(s) - c) < 8]
            group += near[:1]
        if len(group) == 4:
            yield group


if __name__ == "__main__":
    if not (DATA / "lidc.zip").exists():
        urllib.request.urlretrieve(URL, DATA / "lidc.zip")
    scores, worst, scans = [], [], 0
    with zipfile.ZipFile(DATA / "lidc.zip") as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".xml"):
                continue
            root = ET.fromstring(z.read(name))
            doctors = outlines(root)
            if len(doctors) != 4:
                continue
            scans += 1
            for group in same_spots(doctors):
                d = dice_of_pairs(group)[0]
                scores.append(np.mean(d))
                worst.append(np.min(d))
    s = np.array(scores)
    print(f"{scans} scans, {len(s)} spots that all four doctors have outlined")
    print(f"Dice between two doctors: mean {s.mean():.2f}, middle {np.median(s):.2f}")
    print(f"one spot in ten is below {np.percentile(s, 10):.2f}")
