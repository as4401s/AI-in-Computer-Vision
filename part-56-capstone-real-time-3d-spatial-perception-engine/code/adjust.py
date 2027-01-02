"""adjust.py : layer 2, the old friend from part 29: bundle adjustment. The one pass is fast, but a bit wrong.
So we look for corners that many photos share, and then we move all cameras and all points a little, until everything fits.

What it needs:   numpy, scipy, opencv-python, and FOLDER/pass.npz (made by map3d.py)
What to expect:  about two minutes, and a file cameras.npz

  python adjust.py ../data/table1
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

NEIGHBOURS, TRACKS = (1, 2, 3, 5, 8, 12), 2600


def corners(photo):
    """Special points (SIFT), and the corners of the printed markers."""
    grey = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    points, notes = cv2.SIFT_create(4000, contrastThreshold=.02).detectAndCompute(grey, None)
    notes = np.sqrt(notes / (notes.sum(1, keepdims=True) + 1e-7))               # RootSIFT, from part 8
    finder = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    finder_settings = finder.getDetectorParameters()
    finder_settings.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    finder.setDetectorParameters(finder_settings)
    quads, names, _ = finder.detectMarkers(grey)
    special = {(int(n), k): q[0][k] + .5 for q, n in zip(quads, [] if names is None else names.ravel()) for k in range(4)}
    return np.array([p.pt for p in points]) + .5, notes.astype(np.float32), special


def tracks(looks, cams, lens):
    """The same corner in many photos becomes one track. A pair counts only if the first guess of the cameras allows it."""
    parent = {}

    def root(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    Ki = np.linalg.inv(lens)
    for i in range(len(looks)):
        for step in NEIGHBOURS:
            j = i + step
            if j >= len(looks):
                break
            M = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False).knnMatch(looks[i][1], looks[j][1], 2)
            pair = np.array([(m.queryIdx, m.trainIdx) for m, n in M if m.distance < .75 * n.distance])
            if len(pair) < 8:
                continue
            a, b = looks[i][0][pair[:, 0]], looks[j][0][pair[:, 1]]
            try:
                F, good = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, 1.0, .9999, 5000)
            except cv2.error:                                                   # these two photos have nothing in common
                continue
            if F is None or F.shape != (3, 3):
                continue
            T = cams[j] @ np.linalg.inv(cams[i])                                # does the first guess say about the same?
            t = T[:3, 3]
            G = Ki.T @ np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ T[:3, :3] @ Ki
            line = np.c_[a, np.ones(len(a))] @ G.T
            off = np.abs((np.c_[b, np.ones(len(b))] * line).sum(1)) / np.linalg.norm(line[:, :2], axis=1)
            for p, q in pair[(good.ravel() > 0) & (off < 25)]:
                parent[root((i, p))] = root((j, q))
    groups = {}
    for key in parent:
        groups.setdefault(root(key), []).append(key)
    out = [{i: looks[i][0][p] for i, p in g} for g in groups.values() if len({i for i, _ in g}) == len(g) >= 4]
    for key in {k for look in looks for k in look[2]}:                          # a marker corner has a name, so it needs no search
        g = {i: look[2][key] for i, look in enumerate(looks) if key in look[2]}
        if len(g) >= 3:
            out.append(g)
    return sorted(out, key=lambda g: -len(g))


def project(six, points, lens):
    """Where does a camera (three numbers for the turn, three for the place) see a point?"""
    w, t = six[:, :3], six[:, 3:]
    a = np.linalg.norm(w, axis=1, keepdims=True) + 1e-12
    k = w / a
    c, s = np.cos(a), np.sin(a)
    p = points * c + np.cross(k, points) * s + k * (k * points).sum(1, keepdims=True) * (1 - c) + t
    return lens[0] * p[:, :2] / p[:, 2:] + lens[1:3]


if __name__ == "__main__":
    folder, start = Path(sys.argv[1]), time.time()
    photos = [cv2.imread(str(f))[..., ::-1].copy() for f in sorted(folder.glob("*.jpg"))]
    first = np.load(folder / "pass.npz")
    H, W = photos[0].shape[:2]
    h, w = first["depth"].shape[1:]
    lens = first["intrinsics"].mean(0) * [[W / w], [H / h], [1]]
    lens[0, 0] = lens[1, 1] = (lens[0, 0] + lens[1, 1]) / 2
    cams = np.tile(np.eye(4), (len(photos), 1, 1))
    cams[:, :3] = first["extrinsics"][:, :3]
    looks = [corners(p) for p in photos]
    T = tracks(looks, cams, lens)
    print(f"{len(T)} corners are in at least 4 photos ({time.time() - start:.0f} s)", flush=True)
    T = T[:TRACKS]
    six = np.array([np.r_[cv2.Rodrigues(c[:3, :3])[0].ravel(), c[:3, 3]] for c in cams])
    ci = np.array([i for g in T for i in g])
    pi = np.array([k for k, g in enumerate(T) for _ in g])
    uv = np.array([g[i] for g in T for i in g])

    def meet(six, f):
        """Where do the rays of a track meet?"""
        R = np.array([cv2.Rodrigues(s[:3])[0] for s in six])
        way = np.einsum("nji,nj->ni", R[ci], np.c_[(uv - lens[:2, 2]) / f, np.ones(len(uv))])
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        eye = -np.einsum("nji,nj->ni", R, six[:, 3:])[ci]
        flat = np.eye(3) - way[:, :, None] * way[:, None]
        A, b = np.zeros((len(T), 3, 3)), np.zeros((len(T), 3))
        np.add.at(A, pi, flat)
        np.add.at(b, pi, np.einsum("nij,nj->ni", flat, eye))
        return np.linalg.solve(A + 1e-9 * np.eye(3), b[..., None])[..., 0]

    n, f, keep = len(six), lens[0, 0], np.ones(len(uv), bool)
    X = meet(six, f)
    for round_ in range(4):
        x0 = np.r_[six.ravel(), np.log(f), X.ravel()]
        c_, p_, t_ = ci[keep], pi[keep], uv[keep]

        def wrong(x):
            return (project(x[:6 * n].reshape(n, 6)[c_], x[6 * n + 1:].reshape(-1, 3)[p_], [np.exp(x[6 * n]), *lens[:2, 2]]) - t_).ravel()

        rows, S = np.arange(2 * len(c_)), lil_matrix((2 * len(c_), len(x0)), dtype=int)
        for k in range(6):
            S[rows, 6 * np.repeat(c_, 2) + k] = 1
        for k in range(3):
            S[rows, 6 * n + 1 + 3 * np.repeat(p_, 2) + k] = 1
        S[:, 6 * n] = 1
        before = np.median(np.linalg.norm(wrong(x0).reshape(-1, 2), axis=1))
        r = least_squares(wrong, x0, jac_sparsity=S, method="trf", loss="soft_l1", f_scale=1., x_scale="jac", max_nfev=12, tr_solver="lsmr")
        six, f, X = r.x[:6 * n].reshape(n, 6), np.exp(r.x[6 * n]), r.x[6 * n + 1:].reshape(-1, 3)
        miss = np.linalg.norm(project(six[ci], X[pi], [f, *lens[:2, 2]]) - uv, axis=1)
        keep = miss < max(1.5, 4 * np.median(miss[keep]))
        print(f"round {round_ + 1}: the corners are {before:.2f} pixels off, and then {np.median(miss[keep]):.2f}   ({time.time() - start:.0f} s)", flush=True)
    lens[0, 0] = lens[1, 1] = f
    views = np.tile(np.eye(4), (n, 1, 1))
    views[:, :3, :3], views[:, :3, 3] = [cv2.Rodrigues(s[:3])[0] for s in six], six[:, 3:]
    np.savez(folder / "cameras.npz", views=views, K=lens, width=W, height=H, points=X, ci=ci[keep], pi=pi[keep], uv=uv[keep])
