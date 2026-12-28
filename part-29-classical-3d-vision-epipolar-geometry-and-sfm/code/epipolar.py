"""Two photos of one desk: from matching points to the movement of the camera, and to points in 3D. All with NumPy.

What it needs:   numpy, opencv-python (only to read the photos and for the SIFT points), the desk photos (see data/README.md)
Try it:          python epipolar.py
What to expect:  a few seconds. The 8-point algorithm with RANSAC finds the turn of the camera, and we compare it with the truth
"""
import cv2
import numpy as np

from photos import BEND, DATA, K, between, desk, read


def ones(p):
    return np.c_[p, np.ones(len(p))]


def eight_points(p, q):
    """The fundamental matrix F from 8 or more pairs of points: for every pair, q F p = 0."""
    def middle(x):                                                        # move the points to the middle, and make them small
        c, s = x.mean(0), np.sqrt(2) / np.linalg.norm(x - x.mean(0), axis=1).mean()
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])
    A, B = middle(p), middle(q)
    x, y = ones(p) @ A.T, ones(q) @ B.T
    rows = (y[:, :, None] * x[:, None, :]).reshape(-1, 9)                 # one row with nine numbers for every pair
    F = np.linalg.svd(rows)[2][-1].reshape(3, 3)
    u, s, v = np.linalg.svd(F)
    F = u @ np.diag([s[0], s[1], 0]) @ v                                  # all epipolar lines must meet in one point
    return B.T @ F @ A


def distance(F, p, q):
    """How far is every point from its epipolar line, in pixels? (Sampson distance, for both photos together)"""
    a, b = ones(p) @ F.T, ones(q) @ F
    return np.abs((ones(q) * a).sum(1)) / np.sqrt(a[:, 0] ** 2 + a[:, 1] ** 2 + b[:, 0] ** 2 + b[:, 1] ** 2)


def ransac(p, q, tries=2000, limit=1.5, seed=0):
    """Take eight pairs by chance, count how many others agree, and keep the best answer."""
    luck, best = np.random.default_rng(seed), np.zeros(len(p), bool)
    for _ in range(tries):
        some = luck.choice(len(p), 8, replace=False)
        good = distance(eight_points(p[some], q[some]), p, q) < limit
        if good.sum() > best.sum():
            best = good
    return eight_points(p[best], q[best]), best


def triangulate(P, Q, p, q):
    """Where do the two rays meet? P and Q are the 3 x 4 matrices of the cameras."""
    out = []
    for (x, y), (u, v) in zip(p, q):
        X = np.linalg.svd(np.stack([x * P[2] - P[0], y * P[2] - P[1], u * Q[2] - Q[0], v * Q[2] - Q[1]]))[2][-1]
        out.append(X[:3] / X[3])
    return np.array(out)


def movement(F, p, q):
    """The turn R and the direction t of the camera. Four answers fit, but only one has the points in front of both cameras."""
    u, _, v = np.linalg.svd(K.T @ F @ K)                                  # the essential matrix E = K F K
    W, best = np.array([[0., -1, 0], [1, 0, 0], [0, 0, 1]]), (-1,)
    for turn in (u @ W @ v, u @ W.T @ v):
        turn = turn * np.sign(np.linalg.det(turn))
        for t in (u[:, 2], -u[:, 2]):
            X = triangulate(K @ np.eye(3, 4), K @ np.c_[turn, t], p, q)
            front = ((X[:, 2] > 0) & ((X @ turn.T + t)[:, 2] > 0)).sum()
            if front > best[0]:
                best = (front, turn, t, X)
    return best


def sift(a, b, ratio=.8):
    """The classical way: SIFT points, and the best partner must be clearly better than the second best."""
    find = cv2.SIFT_create(4000)
    (ka, da), (kb, db) = [find.detectAndCompute(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), None) for x in (a, b)]
    pairs = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < ratio * n.distance]
    return np.array([ka[m.queryIdx].pt for m in pairs]), np.array([kb[m.trainIdx].pt for m in pairs])


def degrees(a, b):
    """The angle between two turns, or between two directions."""
    c = (np.trace(a.T @ b) - 1) / 2 if a.ndim == 2 else a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def depth_sensor(file, X):
    """What does the depth sensor say at the places of the points X? (0 = it does not know)"""
    depth = cv2.imread(str(min((DATA / "desk/depth").glob("*.png"), key=lambda f: abs(float(f.stem) - float(file.stem)))), -1) / 5000
    x, y = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, BEND)[0][:, 0].round().astype(int).T
    return np.where((x >= 0) & (x < 640) & (y >= 0) & (y < 480), depth[y.clip(0, 479), x.clip(0, 639)], 0)


if __name__ == "__main__":
    photos = desk()
    a, b = photos[10], photos[15]
    p, q = sift(read(a[0]), read(b[0]))
    R, t = between(a, b)
    print(f"photo {a[0].name} and photo {b[0].name}: {len(p)} pairs of SIFT points")
    cross = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    true_F = np.linalg.inv(K).T @ cross @ R @ np.linalg.inv(K)
    F, good = ransac(p, q)
    print(f"RANSAC keeps {good.sum()} pairs and throws away {(~good).sum()}")
    all_ = eight_points(p, q)
    for name, M in (("8 points, with all pairs", all_), ("8 points, with RANSAC", F)):
        front, turn, way, X = movement(M, p[good], q[good])
        print(f"   {name:25s} turn wrong by {degrees(turn, R):5.2f} degrees, direction wrong by {degrees(way, t):5.2f} degrees, "
              f"{front} of {good.sum()} points in front of both cameras")
    print(f"   the camera really turned by {degrees(np.eye(3), R):.1f} degrees and moved by {100 * np.linalg.norm(t):.0f} centimetres")
    X = X * np.linalg.norm(t)                                             # the photos do not know the scale, so we take it from the truth
    z = depth_sensor(a[0], X)
    near = z > 0
    print(f"triangulation: {len(X)} points, median depth {np.median(X[:, 2]):.2f} metres")
    print(f"   compared with the depth sensor at {near.sum()} points: wrong by {100 * np.median(np.abs(X[near, 2] - z[near])):.1f} centimetres (median)")
    np.savez(DATA / "results/two_photos.npz", p=p, q=q, good=good, F=F, true_F=true_F, X=X, R=R, t=t, turn=turn, way=way)
