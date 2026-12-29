"""free_pairs.py : pairs of pixels without comparing the photos. Two pixels with the same place show the same thing.

What it needs:   see village.py, scipy, and the result of compare.py (the cameras of the old way, to check the pairs)
What to expect:  two photos, 45 degrees apart. The old way (SIFT) finds only a few pairs, the pointmaps give thousands.
"""
import cv2
import numpy as np
import pycolmap
from scipy.spatial import cKDTree

from village import DATA, SIZE, base_da3, look, photos, places, pointmaps


def same_place(a, b, near):
    """For every pixel of photo a the nearest place in photo b, and back again. Both must agree."""
    to_b = cKDTree(b).query(a)
    to_a = cKDTree(a).query(b)[1]
    i = np.arange(len(a))
    good = (to_b[0] < near) & (to_a[to_b[1]] == i)
    return i[good], to_b[1][good]


def off_the_line(pa, pb, F):
    """How many pixels is pb away from the line where it must be? (epipolar line, video 29)"""
    line = np.c_[pa, np.ones(len(pa))] @ F.T
    return np.abs((np.c_[pb, np.ones(len(pb))] * line).sum(1)) / np.linalg.norm(line[:, :2], axis=1)


if __name__ == "__main__":
    A, B = 0, 1
    pictures = photos(8)
    big = pictures[0].shape[1] / SIZE[0]

    # the cameras of the old way give the true lines
    old = pycolmap.Reconstruction(DATA / "out" / "old48" / "0")
    im = {i.name: i for i in old.images.values()}
    ca, cb = im["%03d.jpg" % (6 * A)], im["%03d.jpg" % (6 * B)]
    K = old.cameras[ca.camera_id].calibration_matrix()
    Ta, Tb = ca.cam_from_world().matrix(), cb.cam_from_world().matrix()
    R = Tb[:, :3] @ Ta[:, :3].T
    t = Tb[:, 3] - R @ Ta[:, 3]
    cross = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K).T @ cross @ R @ np.linalg.inv(K)

    # the old way: special points, compare, throw away wrong pairs
    sift = cv2.SIFT_create(8000)
    (ka, da), (kb, db) = [sift.detectAndCompute(pictures[i], None) for i in (A, B)]
    best = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < .75 * n.distance]
    pa, pb = np.float32([ka[m.queryIdx].pt for m in best]), np.float32([kb[m.trainIdx].pt for m in best])
    print("old way:   %5d pairs, %5d of them right (less than 4 pixels from the true line)" % (len(best), (off_the_line(pa, pb, F) < 4).sum()))

    # the new way: the same place in the room
    answer = look(base_da3(), pictures)
    where = pointmaps(answer)
    size = np.linalg.norm(places(answer) - places(answer).mean(0), axis=1).mean()
    v, u = np.mgrid[0:SIZE[1]:2, 0:SIZE[0]:2]
    keep = [answer["depth_conf"][i][v, u].ravel() > 1.5 for i in (A, B)]
    pix = np.stack([u, v], -1).reshape(-1, 2).astype(float)
    i, j = same_place(where[A][v, u].reshape(-1, 3)[keep[0]], where[B][v, u].reshape(-1, 3)[keep[1]], .01 * size)
    qa, qb = pix[keep[0]][i] * big, pix[keep[1]][j] * big
    miss = off_the_line(qa, qb, F)
    print("pointmaps: %5d pairs, %5d of them right (less than 4 pixels from the true line), middle error %.1f pixels" % (len(i), (miss < 4).sum(), np.median(miss)))
    np.savez(DATA / "out" / "pairs.npz", a=qa, b=qb, miss=miss, sa=pa, sb=pb, smiss=off_the_line(pa, pb, F))
