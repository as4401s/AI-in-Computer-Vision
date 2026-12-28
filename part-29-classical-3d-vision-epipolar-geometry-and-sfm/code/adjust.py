"""Bundle adjustment: we shake cameras and points of the desk, and then we move them until everything fits again.

What it needs:   numpy, pycolmap, opencv-python (only to read the result of reconstruct.py)
Try it:          python reconstruct.py desk          and then:   python adjust.py
What to expect:  less than a minute. The error falls from many pixels to less than one
"""
import numpy as np
import pycolmap

from photos import DATA, K

CAMERAS, POINTS = 12, 500


def turned(w, X):
    """Turns points X around the axis w, by the length of w (Rodrigues)."""
    a = np.linalg.norm(w, axis=1, keepdims=True) + 1e-12
    k, c, s = w / a, np.cos(a), np.sin(a)
    return X * c + np.cross(k, X) * s + k * (k * X).sum(1, keepdims=True) * (1 - c)


def errors(x, cam, point, seen):
    """For every place where a point was seen: where does the 3D point land, and how far is it from there?"""
    C, X = x[:6 * CAMERAS].reshape(-1, 6), x[6 * CAMERAS:].reshape(-1, 3)
    Y = turned(C[cam, :3], X[point]) + C[cam, 3:]
    return ((Y[:, :2] / Y[:, 2:]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]] - seen).ravel()


def slopes(x, e, cam, point, seen, h=1e-6):
    """How do the errors change when we move one number a little? Every error depends on 6 numbers of a camera and 3 of a point."""
    J, row = np.zeros((len(e), len(x))), np.arange(len(e))
    owner = np.r_[[6 * np.repeat(cam, 2) + k for k in range(6)], [6 * CAMERAS + 3 * np.repeat(point, 2) + k for k in range(3)]]
    for column in owner:                                                  # so nine small moves are enough for all numbers
        y = x.copy()
        y[np.unique(column)] += h
        J[row, column] = (errors(y, cam, point, seen) - e) / h
    return J.T @ J, J.T @ e


def load():
    """Twelve photos next to each other, and the points that most of them have seen."""
    model = pycolmap.Reconstruction("/tmp/sfm_desk/one")
    images = sorted((i for i in model.images.values() if i.has_pose), key=lambda i: i.name)[:3 * CAMERAS:3]
    where = {i.image_id: k for k, i in enumerate(images)}
    rows = []
    for j, p in model.points3D.items():
        for e in p.track.elements:
            if e.image_id in where:
                rows.append((where[e.image_id], j, *model.images[e.image_id].points2D[e.point2D_idx].xy))
    rows = np.array(rows)
    ids, n = np.unique(rows[:, 1], return_counts=True)
    ids = ids[np.argsort(-n)][:POINTS]
    rows = rows[np.isin(rows[:, 1], ids)]
    X = np.array([model.points3D[int(i)].xyz for i in np.sort(ids)])
    C = np.array([np.r_[i.cam_from_world().rotation.matrix().T.ravel(), i.cam_from_world().translation] for i in images])
    return rows[:, 0].astype(int), np.searchsorted(np.sort(ids), rows[:, 1]), rows[:, 2:], C, X


if __name__ == "__main__":
    import cv2
    cam, point, seen, C, X = load()
    w = np.array([cv2.Rodrigues(c[:9].reshape(3, 3).T)[0].ravel() for c in C])
    size = np.linalg.norm(X - np.median(X, 0), axis=1).mean()
    luck = np.random.default_rng(1)
    x0 = np.r_[np.c_[w + luck.normal(0, .05, w.shape), C[:, 9:] + luck.normal(0, .08 * size, w.shape)].ravel(), (X + luck.normal(0, .15 * size, X.shape)).ravel()]
    print(f"{CAMERAS} cameras with 6 numbers, {len(X)} points with 3 numbers: {len(x0)} unknown numbers; {len(seen)} places in the photos")
    pixels = lambda x: np.linalg.norm(errors(x, cam, point, seen).reshape(-1, 2), axis=1).mean()
    steps = [x0]
    print(f"   shaken:       {pixels(x0):6.2f} pixels wrong on average")
    x, careful = x0, 1e-3
    for step in range(1, 9):
        e = errors(x, cam, point, seen)
        A, g = slopes(x, e, cam, point, seen)
        while True:                                                       # Levenberg-Marquardt: be more careful until the step helps
            new = x - np.linalg.solve(A + careful * np.diag(np.diag(A)), g)
            if (errors(new, cam, point, seen) ** 2).sum() < (e ** 2).sum() or careful > 1e6:
                break
            careful *= 4
        x, careful = new, careful / 5
        steps.append(x)
        print(f"   after step {step}: {pixels(x):5.2f}")
    np.savez(DATA / "results/adjust.npz", steps=np.array(steps), cam=cam, point=point, seen=seen, errors=[pixels(s) for s in steps])
