"""Direct visual odometry: no corners at all. We move the second picture until the brightness fits.

Try it:          python direct.py
You need:        numpy, opencv-python, and the film of the office with its depth pictures (see data/README.md)
What comes out:  the movement between two pictures, found only from brightness and depth, and compared with the truth
"""
import cv2
import numpy as np

from slam import DATA, K, exp, film

STEPS = {4: 12, 2: 10, 1: 8}                                              # first small pictures, then larger ones


def depth_of(time):
    """The depth picture that belongs to a time, in metres."""
    files = sorted((DATA / "office/depth").glob("*.png"))
    t = np.array([float(f.stem) for f in files])
    i = np.abs(t - time).argmin()
    return cv2.imread(str(files[i]), -1) / 5000., t[i]


def small(im, k):
    """The same picture, k times smaller."""
    return im if k == 1 else cv2.resize(im, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)


def between_pixels(im, m):
    """The brightness between four pixels (bilinear)."""
    x, y = np.floor(m).astype(int).T
    u, v = m[:, 0] - x, m[:, 1] - y
    return (1 - v) * ((1 - u) * im[y, x] + u * im[y, x + 1]) + v * ((1 - u) * im[y + 1, x] + u * im[y + 1, x + 1])


def move(a, z, b, watch=None):
    """Find R and t, so that every pixel of a lands on a pixel of b with the same brightness (Gauss-Newton)."""
    R, t = np.eye(3), np.zeros(3)
    for k, rounds in STEPS.items():
        A, B = small(a, k).astype(np.float32), small(b, k).astype(np.float32)
        Z = z[k // 2::k, k // 2::k][:A.shape[0], :A.shape[1]]
        f, c = np.array([K[0, 0], K[1, 1]]) / k, (np.array([K[0, 2], K[1, 2]]) + .5) / k - .5
        gx, gy = cv2.Sobel(B, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(B, cv2.CV_32F, 0, 1, scale=1 / 8)
        v, u = np.nonzero((Z > .3) & (Z < 6))
        X = np.c_[(u - c[0]) / f[0], (v - c[1]) / f[1], np.ones(len(u))] * Z[v, u][:, None]      # every pixel is a point in the room
        for _ in range(rounds):
            Y = X @ R.T + t
            m = (Y[:, :2] / Y[:, 2:] * f + c)
            ok = (Y[:, 2] > .1) & (m[:, 0] > 1) & (m[:, 1] > 1) & (m[:, 0] < B.shape[1] - 2) & (m[:, 1] < B.shape[0] - 2)
            e = between_pixels(B, m[ok]) - A[v[ok], u[ok]]                                 # the difference in brightness
            if watch is not None:
                watch.append((k, float(np.abs(e).mean()), R.copy(), t.copy()))
            y, dx, dy = Y[ok], between_pixels(gx, m[ok]) * f[0], between_pixels(gy, m[ok]) * f[1]
            p = np.c_[dx / y[:, 2], dy / y[:, 2], -(dx * y[:, 0] + dy * y[:, 1]) / y[:, 2] ** 2]
            J = np.c_[np.cross(y, p), p]                                  # turn, and move
            w = 1 / np.maximum(1, np.abs(e) / 8)                          # shiny spots may not pull too hard
            d = -np.linalg.solve(J.T @ (w[:, None] * J), J.T @ (w * e))
            R, t = exp(d[:3]) @ R, exp(d[:3]) @ t + d[3:]
    return R, t


def quaternion(x, y, z, w):
    """A 3 x 3 rotation from the four numbers in the file."""
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


if __name__ == "__main__":
    files, times, truth, turn = film()
    rows = []
    for start in range(200, 2500, 230):
        z, tz = depth_of(times[start])
        a = np.abs(times - tz).argmin()                                   # the colour picture next to the depth picture
        for far in (3, 8):
            b, watch = a + far, []
            A, B = cv2.imread(str(files[a]), 0), cv2.imread(str(files[b]), 0)
            R, t = move(A, z, B, watch)
            Ra, Rb = quaternion(*turn[a]), quaternion(*turn[b])
            Rt, tt = Rb.T @ Ra, Rb.T @ (truth[a] - truth[b])
            off = np.degrees(np.linalg.norm(cv2.Rodrigues(R.T @ Rt)[0]))
            rows.append((far, 100 * np.linalg.norm(tt), 100 * np.linalg.norm(t - tt), off, watch[0][1], watch[-1][1]))
            print(f"pictures {a:4d} and {b:4d}: the camera moved {rows[-1][1]:4.1f} cm; found with brightness, wrong by {rows[-1][2]:4.1f} cm and {off:4.2f} degrees")
    rows = np.array(rows)
    for far in (3, 8):
        r = rows[rows[:, 0] == far]
        print(f"{far} pictures apart ({far / 30:.1f} s): moved {np.median(r[:, 1]):.1f} cm, wrong by {np.median(r[:, 2]):.1f} cm (median of {len(r)})")
