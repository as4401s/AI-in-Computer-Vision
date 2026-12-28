"""Relocalisation: the camera is lost, or somebody has switched it on in the middle of the room. Where is it?

Try it:          python relocalise.py               (needs data/results/slam.npz from slam.py)
You need:        numpy, opencv-python, and the film of the office
What comes out:  for single pictures, without any memory of the picture before: the place of the camera, and how wrong it is
"""
import cv2
import numpy as np

from slam import DATA, K, compare, film, project, similar


def describe_map(S, files, every=4):
    """Look at every fourth keyframe, and store what our 3D points look like there."""
    sift, D, P = cv2.SIFT_create(1500), [], []
    for k in range(0, len(S["kf"]), every):
        key, d = sift.detectAndCompute(cv2.imread(str(files[S["kf"][k]]), 0), None)
        at = np.array([q.pt for q in key])
        near = np.where((S["start"] <= k) & (S["start"] > k - 12))[0]     # points that this keyframe can see
        p, Y = project(S["R"][k], S["t"][k], S["X"][near])
        inside = (Y[:, 2] > 0) & (p > 0).all(1) & (p[:, 0] < 640) & (p[:, 1] < 480)
        near, p = near[inside], p[inside]
        gap = np.linalg.norm(at[:, None] - p[None], axis=2)
        j = gap.argmin(1)
        ok = gap[np.arange(len(at)), j] < 2                               # a corner that lies on one of our points
        D.append(d[ok]); P.append(S["X"][near[j[ok]]])
    return np.vstack(D), np.vstack(P)


def where(im, D, P):
    """The place of one picture: compare its corners with the whole map, then PnP with RANSAC."""
    key, d = cv2.SIFT_create(1500).detectAndCompute(im, None)
    m = [x for x, y in cv2.BFMatcher().knnMatch(d, D, k=2) if x.distance < .8 * y.distance or np.linalg.norm(P[x.trainIdx] - P[y.trainIdx]) < .05]
    if len(m) < 10:
        return None
    X, p = np.array([P[x.trainIdx] for x in m]), np.array([key[x.queryIdx].pt for x in m])
    fine, r, t, good = cv2.solvePnPRansac(X, p, K, None, iterationsCount=1000, reprojectionError=4., confidence=.999)
    if not fine or len(good) < 12:
        return None
    r, t = cv2.solvePnPRefineLM(X[good[:, 0]], p[good[:, 0]], K, None, r, t)
    return cv2.Rodrigues(r)[0], t[:, 0], p[good[:, 0]], X[good[:, 0]], len(m)


if __name__ == "__main__":
    files, times, truth, _ = film()
    S = dict(np.load(DATA / "results/slam.npz"))
    D, P = describe_map(S, files)
    print(f"the map knows {len(D)} descriptions")
    s, R0, t0 = similar(S["final"], S["truth"])                           # from the map to metres
    luck = np.random.default_rng(30)
    pictures = np.sort(luck.choice(np.setdiff1d(np.arange(60, len(files)), S["kf"]), 60, replace=False))
    found, wrong = [], []
    for n in pictures:
        out = where(cv2.imread(str(files[n]), 0), D, P)
        if out is None:
            continue
        R, t, *_ = out
        found.append(n)
        wrong.append(100 * np.linalg.norm((s * R0 @ (-R.T @ t) + t0) - truth[n]))
    print(f"{len(pictures)} single pictures: {len(found)} found their place; {np.median(wrong):.1f} cm from the truth (median), {np.mean(np.array(wrong) < 20) * 100:.0f} % closer than 20 cm")
    np.savez(DATA / "results/relocalise.npz", pictures=pictures, found=found, wrong=wrong)
