"""A small SLAM system with one camera, in plain OpenCV and NumPy.

Try it:          python slam.py                     (about three minutes for 2585 pictures)
You need:        numpy, opencv-python, scipy, pycolmap, and the film of the office (see data/README.md)
What comes out:  the way of the camera, first only with visual odometry, then with loop closure,
                 and how far both are away from the truth (ATE and RPE). Everything is saved in data/results/slam.npz

The front end:   follow corners from picture to picture, and find the place of the camera from known points (PnP)
Keyframes:       only some pictures are kept; from them, we calculate new points and adjust the last ten together
The back end:    when we see the first place again, we close the loop and bend the whole way (pose graph)
"""
import pathlib
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
K = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1]])           # the lens of the camera (from the page of the dataset)
WINDOW = 10                                                               # so many keyframes are adjusted together


def film():
    """All pictures (grey) with their times, and the true places of the camera at these times."""
    files = sorted((DATA / "office/rgb").glob("*.[jp][pn]g"))
    t = np.array([float(f.stem) for f in files])
    truth = np.array([line.split() for line in open(DATA / "office/groundtruth.txt") if line[0] != "#"], float)
    near = np.abs(truth[:, 0][None] - t[:, None]).argmin(1)
    return files, t, truth[near, 1:4], truth[near, 4:8]


def grey(picture):
    """A picture from a file, or a picture that is already here."""
    return picture if isinstance(picture, np.ndarray) else cv2.imread(str(picture), 0)


def exp(r):
    """A small turn, given by three numbers, as a 3 x 3 rotation."""
    return cv2.Rodrigues(np.asarray(r, float))[0]


def project(R, t, X):
    """Where the points X of the room land in the picture of a camera."""
    Y = X @ R.T + t
    return Y[:, :2] / Y[:, 2:] * [K[0, 0], K[1, 1]] + K[:2, 2], Y


def adjust(poses, points, cam, pt, seen, fixed=2, rounds=6):
    """Bundle adjustment: move cameras and points until the errors in the pictures are small. The first cameras stay."""
    f = np.array([K[0, 0], K[1, 1]])
    n, m, step = len(poses), len(points), 1e-3
    fixed = min(fixed, n - 1)
    R, t = np.array([p[0] for p in poses]), np.array([p[1] for p in poses])

    def errors(R, t, X):
        Y = np.einsum("nij,nj->ni", R[cam], X[pt]) + t[cam]
        return Y, Y[:, :2] / Y[:, 2:] * f + K[:2, 2] - seen

    Y, e = errors(R, t, points)
    cost = np.minimum((e ** 2).sum(1), 9).sum()
    for _ in range(rounds):
        w = (1 / np.maximum(1, np.linalg.norm(e, axis=1) / 1.5))[:, None, None]      # wrong pairs may not pull too hard
        z = 1 / Y[:, 2]
        J = np.zeros((len(Y), 2, 3))                                      # how the pixel moves when the point moves
        J[:, 0, 0], J[:, 1, 1] = f[0] * z, f[1] * z
        J[:, 0, 2], J[:, 1, 2] = -f[0] * Y[:, 0] * z * z, -f[1] * Y[:, 1] * z * z
        S = np.zeros((len(Y), 3, 3))
        q = Y - t[cam]
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 0], S[:, 1, 2], S[:, 2, 0], S[:, 2, 1] = q[:, 2], -q[:, 1], -q[:, 2], q[:, 0], q[:, 1], -q[:, 0]
        A = np.concatenate([J @ S, J], 2)                                 # for the camera: turn and move
        B = J @ R[cam]                                                    # for the point
        U, V = np.zeros((n, 6, 6)), np.zeros((m, 3, 3))
        a, b, W = np.zeros((n, 6)), np.zeros((m, 3)), np.zeros((n, m, 6, 3))
        np.add.at(U, cam, A.transpose(0, 2, 1) @ (w * A)); np.add.at(V, pt, B.transpose(0, 2, 1) @ (w * B))
        np.add.at(a, cam, (A.transpose(0, 2, 1) @ (w * e[:, :, None]))[:, :, 0]); np.add.at(b, pt, (B.transpose(0, 2, 1) @ (w * e[:, :, None]))[:, :, 0])
        np.add.at(W, (cam, pt), A.transpose(0, 2, 1) @ (w * B))
        better = False
        for _ in range(5):
            Vi = np.linalg.inv(V + (step * np.maximum(1e-6, np.trace(V, axis1=1, axis2=2) / 3))[:, None, None] * np.eye(3))
            WV = np.einsum("cpij,pjk->cpik", W, Vi)
            M = -np.einsum("cpij,dpkj->cidk", WV, W)
            M[np.arange(n), :, np.arange(n)] += U + step * np.eye(6) * np.trace(U, axis1=1, axis2=2)[:, None, None] / 6
            g = (np.einsum("cpij,pj->ci", WV, b) - a)[fixed:].ravel()
            d = np.zeros((n, 6))
            d[fixed:] = np.linalg.solve(M[fixed:, :, fixed:].reshape(6 * (n - fixed), -1), g).reshape(-1, 6)
            dX = np.einsum("pij,pj->pi", Vi, -b - np.einsum("cpij,ci->pj", W, d))
            R2, t2, X2 = np.array([exp(d[c, :3]) @ R[c] for c in range(n)]), t + d[:, 3:], points + dX
            Y2, e2 = errors(R2, t2, X2)
            cost2 = np.minimum((e2 ** 2).sum(1), 9).sum()
            if cost2 < cost:
                R, t, points, Y, e, cost, step, better = R2, t2, X2, Y2, e2, cost2, step / 5, True
                break
            step *= 8
        if not better:
            break
    return [(R[c], t[c]) for c in range(n)], points, np.linalg.norm(e, axis=1)


class Map:
    """Keyframes (pictures that we keep) and points in the room."""

    def __init__(self):
        self.frames, self.poses, self.seen = [], [], []                   # number of the picture, (R, t), {track: place in the picture}
        self.X, self.start = {}, {}                                       # {track: point}, {track: keyframe where it began}

    def add(self, frame, pose, ids, xy):
        self.frames.append(frame); self.poses.append(pose); self.seen.append(dict(zip(ids.tolist(), xy)))
        for i in ids.tolist():
            self.start.setdefault(i, len(self.frames) - 1)

    def new_points(self):
        """Two keyframes see the same corner: calculate where it is in the room (triangulation)."""
        b = len(self.frames) - 1
        for a in range(max(0, b - WINDOW), b):
            ids = [i for i in self.seen[b] if i not in self.X and self.start[i] == a and i in self.seen[a]]
            if not ids:
                continue
            p, q = np.array([self.seen[a][i] for i in ids]), np.array([self.seen[b][i] for i in ids])
            (Ra, ta), (Rb, tb) = self.poses[a], self.poses[b]
            h = cv2.triangulatePoints(K @ np.c_[Ra, ta], K @ np.c_[Rb, tb], p.T.astype(float), q.T.astype(float))
            X = (h[:3] / h[3]).T
            (pa, Ya), (pb, Yb) = project(Ra, ta, X), project(Rb, tb, X)
            ca, cb = -Ra.T @ ta, -Rb.T @ tb
            angle = np.degrees(np.arccos(np.clip(((X - ca) * (X - cb)).sum(1) / np.linalg.norm(X - ca, axis=1) / np.linalg.norm(X - cb, axis=1), -1, 1)))
            ok = (Ya[:, 2] > 0) & (Yb[:, 2] > 0) & (np.linalg.norm(pa - p, axis=1) < 2) & (np.linalg.norm(pb - q, axis=1) < 2) & (angle > 1.2)
            for i, x in zip(np.array(ids)[ok], X[ok]):
                self.X[int(i)] = x

    def adjust_window(self):
        """Adjust the last keyframes and their points together, and throw away points that do not fit."""
        k0 = max(0, len(self.frames) - WINDOW)
        obs = [(k - k0, i, p) for k in range(k0, len(self.frames)) for i, p in self.seen[k].items() if i in self.X]
        count = np.unique([i for _, i, _ in obs], return_counts=True)
        ids = {int(i): n for n, i in enumerate(count[0][count[1] > 1])}
        obs = [(k, ids[i], p) for k, i, p in obs if i in ids]
        cam, pt, xy = np.array([o[0] for o in obs]), np.array([o[1] for o in obs]), np.array([o[2] for o in obs], float)
        poses, X, e = adjust(self.poses[k0:], np.array([self.X[i] for i in ids]), cam, pt, xy)
        self.poses[k0:] = poses
        bad = set(pt[e > 3].tolist())
        for i, n in ids.items():
            self.X[i] = X[n]
            if n in bad:
                del self.X[i]


def follow(a, b, p):
    """Lucas-Kanade: find the corners of picture a in picture b, and go back again to check."""
    lk = dict(winSize=(21, 21), maxLevel=4, criteria=(3, 30, .01))
    q, s1, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **lk)
    r, s2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
    h, w = b.shape
    same = (s1[:, 0] & s2[:, 0]).astype(bool) & (np.linalg.norm(p - r, axis=1) < 1)     # we come back to the start
    inside = (q > 4).all(1) & (q < [w - 5, h - 5]).all(1)
    return q, same & inside


def locate(M, ids, p, guess):
    """Where is the camera? We know some corners as points in the room (PnP)."""
    known = np.array([int(i) in M.X for i in ids])     # already on our map
    X, x = np.array([M.X[int(i)] for i in ids[known]]), p[known].astype(float)
    r, t = cv2.Rodrigues(guess[0])[0], guess[1].reshape(3, 1).copy()
    _, r, t, good = cv2.solvePnPRansac(X, x, K, None, r, t, True, 200, 3., .999)
    r, t = cv2.solvePnPRefineLM(X[good[:, 0]], x[good[:, 0]], K, None, r, t)
    return (cv2.Rodrigues(r)[0], t[:, 0]), known, good[:, 0]


def corners(im, old, n=1100, gap=13):
    """New corners, but only where we do not follow one yet."""
    mask = np.full(im.shape, 255, np.uint8)
    for x, y in old.astype(int):
        cv2.circle(mask, (int(x), int(y)), gap, 0, -1)
    found = cv2.goodFeaturesToTrack(im, max(1, n - len(old)), .004, gap, mask=mask)
    return np.zeros((0, 2), np.float32) if found is None else found[:, 0]


def odometry(files, every=1, say=True):
    """Visual odometry: the place of every camera, one picture after the other. Nothing here knows about loops."""
    M, way, tied = Map(), {}, {}                                          # way: where every camera is; tied: seen from the keyframe before it
    before = grey(files[0])
    p = corners(before, np.zeros((0, 2)))
    ids, last = np.arange(len(p)), len(p)
    M.add(0, (np.eye(3), np.zeros(3)), ids, p)
    way[0], tied[0] = M.poses[0], (0, np.eye(3), np.zeros(3))
    for n in range(every, len(files), every):
        now = grey(files[n])
        q, ok = follow(before, now, p)
        p, ids, before = q[ok], ids[ok], now
        old = np.array([M.seen[-1].get(int(i), (np.nan, np.nan)) for i in ids])
        shift = np.nanmedian(np.linalg.norm(p - old, axis=1))             # how far the corners moved since the last keyframe
        if len(M.frames) == 1:                                            # the start: two pictures give the first points
            if shift < 28:
                continue
            E, good = cv2.findEssentialMat(old, p, K, cv2.RANSAC, .999, 1.)
            _, R, t, good = cv2.recoverPose(E, old, p, K, mask=good)
            M.add(n, (R, t[:, 0]), ids, p)
            M.new_points()
            size = np.median([x[2] for x in M.X.values()])                # one camera does not know metres: we say, half of the points are nearer than 1
            M.X = {i: x / size for i, x in M.X.items()}
            M.poses[-1] = (R, t[:, 0] / size)
        else:
            pose, known, good = locate(M, ids, p, way[max(way)])
            Ra, ta = M.poses[-1]
            way[n], tied[n] = pose, (len(M.frames) - 1, pose[0] @ Ra.T, pose[1] - pose[0] @ Ra.T @ ta)
            wrong = np.ones(known.sum(), bool); wrong[good] = False
            keep = np.ones(len(ids), bool); keep[np.where(known)[0][wrong]] = False
            p, ids = p[keep], ids[keep]
            if shift < 25 and len(good) > 90 and n - M.frames[-1] < 40:
                continue
            fresh = corners(now, p)
            p, ids = np.vstack([p, fresh]).astype(np.float32), np.r_[ids, last + np.arange(len(fresh))]
            last += len(fresh)
            M.add(n, pose, ids, p)
            M.new_points()
        M.adjust_window()
        way[n], tied[n] = M.poses[-1], (len(M.frames) - 1, np.eye(3), np.zeros(3))
        if say and len(M.frames) % 25 == 0:
            print(f"   picture {n:4d}: {len(M.frames)} keyframes, {len(M.X)} points", flush=True)
    return M, tied


def similar(P, Q):
    """The size s, turn R and step t that bring the points P onto the points Q as well as possible (Umeyama)."""
    a, b = P.mean(0), Q.mean(0)
    U, S, V = np.linalg.svd((Q - b).T @ (P - a) / len(P))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ V))])
    R = U @ D @ V
    s = np.trace(np.diag(S) @ D) / ((P - a) ** 2).sum(1).mean()
    return s, R, b - s * R @ a


def loop(M, files, far=40):
    """Do we see an old place again? Compare the last keyframes with old ones, and find how they fit together."""
    sift = cv2.SIFT_create(2500)
    look = {}

    def places(k):                                                        # the descriptions near our own 3D points
        if k not in look:
            im = grey(files[M.frames[k]])
            ids = [i for i in M.seen[k] if i in M.X]
            key, d = sift.compute(im, [cv2.KeyPoint(float(M.seen[k][i][0]), float(M.seen[k][i][1]), 12.) for i in ids])
            look[k] = (ids, d)
        return look[k]

    best = None
    for b in range(len(M.frames) - 1, len(M.frames) - 25, -3):
        for a in range(0, b - far, 3):
            (ia, da), (ib, db) = places(a), places(b)
            m = [x for x, y in cv2.BFMatcher().knnMatch(db, da, k=2) if x.distance < .8 * y.distance]
            if len(m) < 12:
                continue
            P, Q = np.array([M.X[ib[x.queryIdx]] for x in m]), np.array([M.X[ia[x.trainIdx]] for x in m])
            (Ra, ta), (Rb, tb) = M.poses[a], M.poses[b]
            P, Q = P @ Rb.T + tb, Q @ Ra.T + ta                           # both in their own camera
            luck, good = np.random.default_rng(0), np.zeros(len(P), bool)
            for _ in range(300):                                          # RANSAC with three points
                i = luck.choice(len(P), 3, replace=False)
                s, R, t = similar(P[i], Q[i])
                g = np.linalg.norm(s * P @ R.T + t - Q, axis=1) < .05 * Q[:, 2]
                if g.sum() > good.sum():
                    good = g
            if good.sum() >= 12 and (best is None or good.sum() > best[0]):
                best = (int(good.sum()), a, b, similar(P[good], Q[good]), len(m))
    return best


def close(poses, a, b, fit):
    """The pose graph: every keyframe is a knot, neighbours are tied together, and the loop ties the end to the start.
    We move all knots a little (turn, place and size), until all ties fit."""
    n = len(poses)
    R0, t0 = np.array([p[0] for p in poses]), np.array([p[1] for p in poses])
    s, R, t = fit
    ties = [(i, i + 1, 1., R0[i] @ R0[i + 1].T, t0[i] - R0[i] @ R0[i + 1].T @ t0[i + 1]) for i in range(n - 1)]
    ties += [(i, i + 3, 1., R0[i] @ R0[i + 3].T, t0[i] - R0[i] @ R0[i + 3].T @ t0[i + 3]) for i in range(n - 3)]
    ties += [(a, b, s, R, t)] * 6                                         # the loop counts six times

    def knots(x):
        x = np.vstack([np.zeros(7), x.reshape(-1, 7)])                    # the first keyframe stays
        return [(np.exp(v[6]), exp(v[:3]) @ R0[i], v[3:6] + t0[i]) for i, v in enumerate(x)]

    def errors(x):
        k = knots(x); out = []
        for i, j, s, R, t in ties:                                        # camera j, seen from camera i
            (si, Ri, ti), (sj, Rj, tj) = k[i], k[j]
            S, T = si / sj, Ri @ Rj.T
            out.append(np.r_[cv2.Rodrigues(R.T @ T)[0][:, 0] * 3, (ti - S * T @ tj) - t, 3 * np.log(S / s)])
        return np.concatenate(out)

    J = lil_matrix((7 * len(ties), 7 * (n - 1)), dtype=int)
    for r, (i, j, *_) in enumerate(ties):
        for q in (i, j):
            if q:
                J[7 * r:7 * r + 7, 7 * (q - 1):7 * q] = 1
    x = least_squares(errors, np.zeros(7 * (n - 1)), jac_sparsity=J, x_scale="jac", max_nfev=40).x
    return knots(x)


def correct(M, knots):
    """Move the keyframes and the points to their new places."""
    for i, x in M.X.items():
        k = M.start[i]
        (R, t), (s, R2, t2) = M.poses[k], knots[k]
        M.X[i] = R2.T @ ((R @ x + t) - t2) / s                            # the point stays where it is for its own camera
    M.poses = [(R, t / s) for s, R, t in knots]


def weld(M, files, near=40):
    """The same corner got a new number when we came back. Find these twins, and give them one number again."""
    sift, twin = cv2.SIFT_create(2500), {}

    def places(k):
        im = grey(files[M.frames[k]])
        ids = [i for i in M.seen[k] if i in M.X]
        key, d = sift.compute(im, [cv2.KeyPoint(float(M.seen[k][i][0]), float(M.seen[k][i][1]), 12.) for i in ids])
        return ids, d

    old = {a: places(a) for a in range(0, near, 3)}
    for b in range(len(M.frames) - near, len(M.frames), 2):
        ib, db = places(b)
        for a, (ia, da) in old.items():
            for x, y in cv2.BFMatcher().knnMatch(db, da, k=2):
                i, j = ib[x.queryIdx], ia[x.trainIdx]
                if x.distance < .75 * y.distance and i != j and np.linalg.norm(M.X[i] - M.X[j]) < .12:
                    twin.setdefault(i, j)
    for k, seen in enumerate(M.seen):
        for i in [i for i in seen if i in twin]:
            seen.setdefault(twin[i], seen[i])
            del seen[i]
    for i in twin:
        M.X.pop(i, None)
    return len(twin)


def adjust_all(M):
    """Bundle adjustment with all keyframes and all points at once (with COLMAP, because this is a big job).
    We do it twice, and in between, we throw away the places that do not fit."""
    big_adjust(M)
    for k, seen in enumerate(M.seen):
        ids = [i for i in seen if i in M.X]
        at, Y = project(*M.poses[k], np.array([M.X[i] for i in ids]))
        bad = (np.linalg.norm(at - np.array([seen[i] for i in ids]), axis=1) > 2.5) | (Y[:, 2] < 0)
        for i in np.array(ids)[bad]:
            del seen[int(i)]
    return big_adjust(M)


def big_adjust(M):
    """One bundle adjustment with all keyframes and all points."""
    import pycolmap
    world = pycolmap.Reconstruction()
    world.add_camera_with_trivial_rig(pycolmap.Camera(camera_id=1, model="PINHOLE", width=640, height=480, params=[K[0, 0], K[1, 1], K[0, 2], K[1, 2]]))
    track, place = {}, []
    for k, seen in enumerate(M.seen):
        ids = [i for i in seen if i in M.X]
        for n, i in enumerate(ids):
            track.setdefault(i, []).append((k + 1, n))
        R, t = M.poses[k]
        im = pycolmap.Image(name=str(k), keypoints=np.array([seen[i] for i in ids], float), camera_id=1, image_id=k + 1)
        world.add_image_with_trivial_frame(im, pycolmap.Rigid3d(pycolmap.Rotation3d(R), t))
    names = {}
    for i, seen in track.items():
        if len(seen) > 1:
            names[world.add_point3D(M.X[i], pycolmap.Track([pycolmap.TrackElement(a, b) for a, b in seen]), np.zeros(3, np.uint8))] = i
    how = pycolmap.BundleAdjustmentOptions()
    how.refine_focal_length = how.refine_principal_point = how.refine_extra_params = how.print_summary = False
    pycolmap.bundle_adjustment(world, how)
    for n, i in names.items():
        M.X[i] = world.points3D[n].xyz
    for k in range(len(M.frames)):
        pose = world.images[k + 1].cam_from_world()
        M.poses[k] = (pose.rotation.matrix(), np.array(pose.translation))
    return len(names)


def all_places(M, tied, size=None):
    """The place and the turn of every camera. A picture always moves together with the keyframe before it."""
    place, turns = [], []
    for n in sorted(tied):
        k, Rr, tr = tied[n]
        R, t = M.poses[k]
        turns.append(Rr @ R)
        place.append(-turns[-1].T @ (Rr @ t + tr / (1 if size is None else size[k])))
    return np.array(place), np.array(turns)


def compare(places, truth):
    """ATE: lay the whole way onto the truth (turn, move, scale), and measure how far the places are away."""
    s, R, t = similar(places, truth)
    laid = s * places @ R.T + t
    return laid, np.linalg.norm(laid - truth, axis=1)


def rpe(laid, truth, step):
    """RPE: how wrong is one short step of the way?"""
    return np.linalg.norm((laid[step:] - laid[:-step]) - (truth[step:] - truth[:-step]), axis=1)


def report(name, places, truth, step=30):
    """Print ATE and RPE of one way."""
    laid, e = compare(places, truth)
    r = rpe(laid, truth, step)
    print(f"   {name:32s} ATE {100 * np.sqrt((e ** 2).mean()):5.1f} cm, the largest {100 * e.max():4.0f} cm;   RPE in one second {100 * np.sqrt((r ** 2).mean()):4.1f} cm")


if __name__ == "__main__":
    files, times, truth, _ = film()
    walk = np.linalg.norm(np.diff(truth, axis=0), axis=1).sum()
    print(f"{len(files)} pictures, {times[-1] - times[0]:.0f} seconds; the camera walked {walk:.1f} metres")
    t0 = time.time()
    M, tied = odometry(files)
    seconds = time.time() - t0
    frames, kf = np.array(sorted(tied)), np.array(M.frames)
    print(f"visual odometry: {seconds:.0f} seconds, {len(tied) / seconds:.0f} pictures per second, {len(kf)} keyframes, {len(M.X)} points")
    place, _ = all_places(M, tied)
    report("visual odometry", place, truth[frames])
    old, points = [(R.copy(), t.copy()) for R, t in M.poses], {i: x.copy() for i, x in M.X.items()}

    good, a, b, fit, n = loop(M, files)
    print(f"loop: keyframe {b} (picture {kf[b]}) sees the place of keyframe {a} (picture {kf[a]}) again: {n} pairs, {good} fit; everything looks {1 / fit[0]:.2f} times as large as the first time")
    knots = close(M.poses, a, b, fit)
    size = np.array([k[0] for k in knots])
    correct(M, knots)
    graph, _ = all_places(M, tied, size)
    report("after the pose graph", graph, truth[frames])
    twins = weld(M, files)
    left = adjust_all(M)
    final, turns = all_places(M, tied, size)
    print(f"{twins} points were there twice; bundle adjustment with {len(kf)} keyframes and {left} points")
    report("after bundle adjustment", final, truth[frames])
    ids = np.array([i for i in M.X if i in points])
    start = np.array([M.start[i] for i in ids])
    np.savez_compressed(DATA / "results/slam.npz", frames=frames, kf=kf, truth=truth[frames], times=times[frames], place=place, graph=graph, final=final, turns=turns, size=size,
                        R0=np.array([p[0] for p in old]), t0=np.array([p[1] for p in old]), R=np.array([p[0] for p in M.poses]), t=np.array([p[1] for p in M.poses]),
                        ids=ids, start=start, X0=np.array([points[i] for i in ids]), X=np.array([M.X[i] for i in ids]), loop=np.array([a, b, n, good]), loop_size=fit[0])
