"""
Where am I, without satellites?   Visual-inertial odometry   (Video 52)

What it does:  a real drone flies through a real hall for 77 seconds. We only use its movement chip (IMU) and the small
               corners that its one camera has followed. First the chip alone, then both together.
               The method is the MSCKF (Mourikis and Roumeliotis, 2007), written as small as possible.
What it needs: numpy. The flight is in the folder data/.
Run:           python vio.py              (one or two minutes)
What you see:  the chip alone is more than 200 metres off at the end, both together 0.61 metres on average.

The flight: Edged-USLAM data set (CC BY 4.0). We followed the corners with OpenCV and saved only their places.
"""
import os

import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
GRAVITY = np.array([0, 0, -9.81])
# how the camera sits on the chip (from the calibration of the data set)
CAM_R = np.array([[.999905, -.012237, .006325], [.012178, .999882, .009359], [-.006438, -.009281, .999936]])
CAM_T = np.array([.006747, .000728, .034257])


def cross(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0.]])


def turn(v):
    """A small turn around the axis v, by the length of v (in radians)."""
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3) + cross(v)
    k = cross(v / a)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


class VIO:
    """What the drone believes about itself: R turned, p place, v speed, bg and ba the mistakes of the chip (15 numbers),
    and a memory of the last pictures (6 numbers each). P says how unsure it is about every number."""

    def __init__(s, R, sg=.006, sa=.3, sbg=2e-5, sba=3e-4, px=1 / 254, memory=24):
        s.R, s.p, s.v, s.bg, s.ba, s.C = R, np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), []
        s.P = np.diag(np.r_[np.full(2, 2e-4), 1e-8, np.full(3, 1e-8), np.full(3, 1e-6), np.full(3, 1e-5), np.full(3, 2e-2)])
        s.noise, s.px, s.memory, s.tracks = (sg, sa, sbg, sba), px, memory, {}

    # ---- block 1: predict. The chip says what has changed.
    def predict(s, w, a, dt):
        w, a = w - s.bg, a - s.ba
        Ra = s.R @ a
        F = np.eye(15)
        F[:3, :3] = turn(-w * dt); F[:3, 9:12] = -np.eye(3) * dt
        F[6:9, :3] = -s.R @ cross(a) * dt; F[6:9, 12:15] = -s.R * dt
        F[3:6, 6:9] = np.eye(3) * dt; F[3:6, :3] = -s.R @ cross(a) * dt * dt / 2
        s.p = s.p + s.v * dt + .5 * (Ra + GRAVITY) * dt * dt         # speed adds up to the place
        s.v = s.v + (Ra + GRAVITY) * dt                              # acceleration adds up to the speed
        s.R = s.R @ turn(w * dt)
        g, ac, bg, ba = s.noise
        Q = np.zeros(15)
        Q[:3] = g * g * dt; Q[6:9] = ac * ac * dt; Q[9:12] = bg * bg * dt; Q[12:15] = ba * ba * dt
        s.P[:15, :] = F @ s.P[:15, :]; s.P[:, :15] = s.P[:, :15] @ F.T
        s.P[np.arange(15), np.arange(15)] += Q                       # and we get more and more unsure

    def correct(s, H, r, var):
        """The Kalman filter: move everything a bit, so that the mistake r gets smaller."""
        S = H @ s.P @ H.T + np.diag(var)
        K = np.linalg.solve(S, H @ s.P).T
        d, A = K @ r, np.eye(len(s.P)) - K @ H
        s.P = A @ s.P @ A.T + (K * var) @ K.T
        s.P = (s.P + s.P.T) / 2
        s.R = s.R @ turn(d[:3]); s.p = s.p + d[3:6]; s.v = s.v + d[6:9]; s.bg = s.bg + d[9:12]; s.ba = s.ba + d[12:15]
        for i, c in enumerate(s.C):
            e = d[15 + 6 * i:21 + 6 * i]
            c[1] = c[1] @ turn(e[:3]); c[2] = c[2] + e[3:]

    def standing(s, sig=.02):
        """Before the start the drone stands: its speed is zero."""
        H = np.zeros((3, len(s.P))); H[:, 6:9] = np.eye(3)
        s.correct(H, -s.v, np.full(3, sig ** 2))

    # ---- blocks 2 and 3: a new picture comes into the memory, with its corners.
    def picture(s, k, ids, uv):
        J = np.zeros((6, len(s.P))); J[:6, :6] = np.eye(6)
        s.P = np.block([[s.P, s.P @ J.T], [J @ s.P, J @ s.P @ J.T]])
        s.C.append([k, s.R.copy(), s.p.copy()])
        now = set(ids.tolist())
        done = [i for i in s.tracks if i not in now]                 # corners that we have lost
        for i, u in zip(ids.tolist(), uv):
            s.tracks.setdefault(i, {})[k] = u
        full = len(s.C) >= s.memory
        if full:
            done += [i for i in s.tracks if i in now and s.C[0][0] in s.tracks[i] or i in now and len(s.tracks[i]) >= s.memory]
        s.rays(done)
        for i in done:
            s.tracks.pop(i, None)
        if full:
            s.forget(s.C[0][0])

    def forget(s, k):
        keep = [i for i, c in enumerate(s.C) if c[0] != k]
        ix = list(range(15)) + [15 + 6 * i + j for i in keep for j in range(6)]
        s.P, s.C = s.P[np.ix_(ix, ix)], [s.C[i] for i in keep]
        for t in s.tracks.values():
            t.pop(k, None)

    # ---- the correction: all rays to one corner have to meet in one point.
    def rays(s, corners):
        where = {c[0]: i for i, c in enumerate(s.C)}
        cam = [(c[1] @ CAM_R, c[2] + c[1] @ CAM_T) for c in s.C]
        Hs, rs = [], []
        for i in corners:
            seen = [(where[k], u) for k, u in s.tracks[i].items() if k in where]
            if len(seen) < 5 or np.linalg.norm(cam[seen[0][0]][1] - cam[seen[-1][0]][1]) < .03:
                continue
            A, y = np.zeros((3, 3)), np.zeros(3)                     # the point that is closest to all rays
            for j, u in seen:
                R, t = cam[j]
                d = R @ np.array([u[0], u[1], 1.]); d /= np.linalg.norm(d)
                M = np.eye(3) - np.outer(d, d); A += M; y += M @ t
            if np.linalg.cond(A) > 3e4:
                continue
            X, ok = np.linalg.solve(A, y), True
            for _ in range(5):                                       # and then the best place, measured in the pictures
                JJ, g = np.zeros((3, 3)), np.zeros(3)
                for j, u in seen:
                    R, t = cam[j]; q = R.T @ (X - t)
                    if q[2] < .2:
                        ok = False; break
                    Jh = np.array([[1 / q[2], 0, -q[0] / q[2] ** 2], [0, 1 / q[2], -q[1] / q[2] ** 2]]) @ R.T
                    JJ += Jh.T @ Jh; g += Jh.T @ (u - q[:2] / q[2])
                if not ok:
                    break
                X = X + np.linalg.solve(JJ + 1e-9 * np.eye(3), g)
            if not ok:
                continue
            m = len(seen)
            Hx, Hf, r = np.zeros((2 * m, len(s.P))), np.zeros((2 * m, 3)), np.zeros(2 * m)
            for n, (j, u) in enumerate(seen):
                _, Rb, pb = s.C[j]; R, t = cam[j]; q = R.T @ (X - t)
                if q[2] < .2 or q[2] > 40:
                    ok = False; break
                h = np.array([[1 / q[2], 0, -q[0] / q[2] ** 2], [0, 1 / q[2], -q[1] / q[2] ** 2]])
                Hx[2 * n:2 * n + 2, 15 + 6 * j:18 + 6 * j] = h @ CAM_R.T @ cross(Rb.T @ (X - pb))
                Hx[2 * n:2 * n + 2, 18 + 6 * j:21 + 6 * j] = -h @ R.T
                Hf[2 * n:2 * n + 2] = h @ R.T
                r[2 * n:2 * n + 2] = u - q[:2] / q[2]                # how far do the rays miss each other?
            if not ok:
                continue
            U = np.linalg.svd(Hf)[0][:, 3:]                          # we don't keep the point itself, only what it says about us
            H, r = U.T @ Hx, U.T @ r
            S = H @ s.P @ H.T + np.eye(len(r)) * s.px ** 2
            if r @ np.linalg.solve(S, r) > len(r) + 2.5 * np.sqrt(2 * len(r)):
                continue                                             # this corner doesn't fit at all: somebody followed the wrong one
            Hs.append(H); rs.append(r)
        if Hs:
            H, r = np.concatenate(Hs), np.concatenate(rs)
            if len(r) > H.shape[1]:
                Q, T = np.linalg.qr(H); H, r = T, Q.T @ r
            s.correct(H, r, np.full(len(r), s.px ** 2))


def fly(flight, camera=True, later=.012):
    """Goes through the whole flight, picture by picture. The clock of the chip is 12 milliseconds behind the camera."""
    U = flight["imu"].copy(); U[:, 0] += later
    begin = U[U[:, 0] < 1.0]                                         # the drone stands: gravity tells us what is down
    a, w = begin[:, 1:4].mean(0), begin[:, 4:7].mean(0)
    z = a / np.linalg.norm(a); x = np.cross([0, 1., 0] if abs(z[1]) < .9 else [1., 0, 0], z); x /= np.linalg.norm(x)
    s = VIO(np.stack([x, np.cross(z, x), z])); s.bg = w.copy()
    first = np.r_[0, np.cumsum(flight["corners"])]; j, way, scale = 0, [], 9.81 / np.linalg.norm(a)
    for n, k in enumerate(flight["picture"]):
        t = flight["picture_time"][k]
        while j < len(U) - 1 and U[j, 0] < t:
            s.predict((U[j, 4:7] + U[j + 1, 4:7]) / 2, (U[j, 1:4] + U[j + 1, 1:4]) / 2 * scale, U[j + 1, 0] - U[j, 0]); j += 1
        if camera:
            s.picture(int(k), flight["ids"][first[n]:first[n + 1]], flight["uv"][first[n]:first[n + 1]].astype(np.float64))
        q = U[max(0, j - 60):j + 1]
        if len(q) > 50 and q[:, 4:7].std(0).max() < .02 and q[:, 1:4].std(0).max() < .12 and t < 12:
            s.standing()
        way.append([t, *s.p])
    return np.array(way)


def lay_over(A, B):
    """Turn and shift the way A until it lies best over the way B."""
    a, b = A.mean(0), B.mean(0)
    U, _, V = np.linalg.svd((B - b).T @ (A - a))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V
    return (A - a) @ R.T + b, R


if __name__ == "__main__":
    flight = dict(np.load(DATA + "/flight.npz"))
    T = flight["truth"]                                              # cameras on the walls of the hall have measured the real way
    both = fly(flight)
    true = np.stack([np.interp(both[:, 0], T[:, 0], T[:, i]) for i in (1, 2, 3)], 1)
    mine, R = lay_over(both[:, 1:], true)
    off = np.linalg.norm(mine - true, axis=1)
    alone = fly(flight, camera=False)
    chip = (alone[:, 1:] - alone[0, 1:]) @ R.T + true[0]
    lost = np.linalg.norm(chip - true, axis=1)
    print(f"the flight: {np.linalg.norm(np.diff(true, axis=0), axis=1).sum():.1f} metres in {both[-1, 0] - both[0, 0]:.1f} seconds")
    for t in (10, 20, 30, 77):
        k = min(np.searchsorted(both[:, 0] - both[0, 0], t), len(both) - 1)
        print(f"after {t} seconds: the chip alone is {lost[k]:.1f} metres off, chip and camera {off[k]:.1f}")
    print(f"chip and camera, on average: {off.mean():.2f} metres")
