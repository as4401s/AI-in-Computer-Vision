"""Look once and go blind, or look again and again while the hand moves? (visual servoing)

While the hand is on its way, somebody pushes the thing 5 cm. Or the camera sits a little different than we believe.

    python servo.py                 # one mug, pushed: prints the error of every look
    python servo.py test push       # 64 things, 2 places: 5 cm pushed
    python servo.py test camera     # the camera is turned by 5 degrees, and sits 2 cm wrong
    python servo.py test nothing    # nobody disturbs the robot
    python servo.py degrees         # blind, with a camera that is turned by 0, 1, 2, 3, 5, 8 degrees
"""
import sys
from multiprocessing import Pool
import numpy as np
from scipy.spatial import cKDTree
from robot_world import World, SIZE, CAMERA, TIP, DOWN, turn_z, height, mj
from grasp import height_map, plan, to_world

NAMES, MIDDLE = list(SIZE), (.5, 0)


def wrong_camera(seed, degrees, mm):
    """the real camera and the camera in our heads: a small turn and a small shift, in a random direction"""
    r = np.random.default_rng([seed, 5])
    axis = r.normal(0, 1, 3)
    axis /= np.linalg.norm(axis)
    q, E = np.zeros(4), np.zeros(9)
    mj.mju_axisAngle2Quat(q, axis, np.radians(degrees))
    mj.mju_quat2Mat(E, q)
    t = r.normal(0, 1, 3)
    return E.reshape(3, 3), t / np.linalg.norm(t) * mm / 1000


def find_table(P, r):
    """where is the table? 80 times three random points, and the plane that fits to most of the others wins (RANSAC)"""
    q = P.reshape(-1, 3)
    q = q[r.integers(0, len(q), 900)]
    best, plane = 0, None
    for _ in range(80):
        a, b, c = q[r.integers(0, len(q), 3)]
        n = np.cross(b - a, c - a)
        size = np.linalg.norm(n)
        if size < 1e-6:
            continue
        n /= size
        n *= np.sign(n[2]) or 1
        if n[2] < .97:
            continue                                               # a table is flat
        m = q.mean(0)
        if abs((a @ n - m[0] * n[0] - m[1] * n[1]) / n[2]) > .035:
            continue
        k = (np.abs((q - a) @ n) < .0035).sum()
        if k > best:
            best, plane = k, (n, a)
    if plane is None:
        return np.array([0, 0, 1.]), np.zeros(3)
    n, a = plane
    near = q[np.abs((q - a) @ n) < .0045]
    n = np.linalg.svd(near - near.mean(0))[2][2]
    return n * np.sign(n[2]), near.mean(0)


class Eye:
    """everything that the robot sees, in the world that it believes in"""
    def __init__(self, w, X, r):
        _, depth = w.look(noise=r, colour=False)
        Rh = w.pose()[1]
        self.R, self.c = Rh @ X[0], w.d.xpos[w.hand] + Rh @ X[1]
        P = w.points(depth, (self.c, self.R))
        self.n, self.a = find_table(P, r)
        self.p = P.reshape(-1, 3)
        self.h = (self.p - self.a) @ self.n                        # how high over the table?

    def thing(self, far):
        k = (self.h > .008) & (self.h < .3) & (np.hypot(self.p[:, 0] - .5, self.p[:, 1]) < far)
        return np.concatenate([self.p[k][:, :2], self.h[k][:, None]], 1)


def first_look(w, X, r):
    """plan the grasp, and remember the shape of the thing"""
    e = Eye(w, X, r)
    G = plan(height_map(np.concatenate([e.p[:, :2], e.h[:, None]], 1), MIDDLE))
    if not G:
        return None
    p = to_world(G[0], MIDDLE)
    p[2] = max(p[2], .004)
    shape = e.thing(.3)
    shape = shape[r.permutation(len(shape))[:4000]]
    return dict(p=p, angle=G[0][3], opening=G[0][4], shape=shape, tree=cKDTree(shape), c=shape[:, :2].mean(0))


def follow(w, X, M, T, r):
    """where is the thing now? Lay the remembered shape over the new points: a shift and a turn (ICP)"""
    e = Eye(w, X, r)
    S = e.thing(.35)
    if len(S) < 60:
        return None                                                # lost it
    S, best = S[r.permutation(len(S))[:500]], None
    for extra, free in ((0, 0), (0, 1)) if T["sure"] else ((-.5, 1), (0, 0), (0, 1), (.5, 1)):
        a, t = T["a"] + extra, T["t"].copy()
        c, s = np.cos(a), np.sin(a)
        if not T["sure"]:
            t = S[:, :2].mean(0) - np.array([[c, -s], [s, c]]) @ M["c"]
        for _ in range(25):
            c, s = np.cos(a), np.sin(a)
            B = np.concatenate([(S[:, :2] - t) @ np.array([[c, -s], [s, c]]), S[:, 2:]], 1)
            d, i = M["tree"].query(B)                              # the closest point of the remembered shape
            good = d < max(.006, np.percentile(d, 80))
            A, U = M["shape"][i[good]][:, :2], S[good][:, :2]
            ca, cu = A.mean(0), U.mean(0)
            if free:
                Y = (A - ca).T @ (U - cu)
                a = np.arctan2(Y[0, 1] - Y[1, 0], Y[0, 0] + Y[1, 1])
                c, s = np.cos(a), np.sin(a)
            t = cu - np.array([[c, -s], [s, c]]) @ ca
        err = np.sort(d)[:int(len(d) * .8)].mean() * (1. if free else .8)      # round things: no turn is the best turn
        if best is None or err < best[2]:
            best = (a, t, err)
    a, t, _ = best
    c, s = np.cos(a), np.sin(a)
    p = np.array([[c, -s], [s, c]]) @ M["p"][:2] + t
    z = e.a[2] - (e.n[0] * (p[0] - e.a[0]) + e.n[1] * (p[1] - e.a[1])) / e.n[2] + M["p"][2]
    return dict(a=a, t=t, sure=True), M["angle"] + a, e.R.T @ (np.array([p[0], p[1], z]) - e.c), e.R      # the place for the camera


def push(w, d, a, n=15):
    """somebody pushes the thing by d, and turns it by a"""
    i = w.q[0]
    for _ in range(n):
        w.d.qpos[i:i + 2] += d / n
        q = np.zeros(4)
        mj.mju_mulQuat(q, np.array([np.cos(a / n / 2), 0, 0, np.sin(a / n / 2)]), w.d.qpos[i + 3:i + 7])
        w.d.qpos[i + 3:i + 7] = q
        w.step(.02)


def small_step(w, p, R):
    q, _ = w.joints_for(p, R, w.goal, 12)
    g = w.goal.copy()
    for k in range(1, 6):
        w.goal = g + (q - g) * k / 5
        w.step(.02)


def trial(a, say=False):
    name, seed, mode, pushed, degrees, mm = a
    r = np.random.default_rng([seed, 31, sum(map(ord, name))])
    w = World([name], width=320, height=240)
    w.put(0, .5 + r.uniform(-.05, .05), r.uniform(-.07, .07), .02, r.uniform(0, 6.28))
    w.step(.8)
    w.move(np.array([.5, 0, .38]), DOWN, .6)
    w.step(.3)
    real = w.d.xmat[w.hand].reshape(3, 3).T @ w.camera_pose()[1]
    E, t = wrong_camera(seed, degrees, mm)
    X = (real @ E, CAMERA + t)                                     # this is what the robot believes
    tip = real.T @ (np.array([0, 0, TIP]) - CAMERA)                # where the finger tips are in the picture. That never changes
    forward, close = real.T @ np.array([0, 0, 1.]), real.T @ np.array([0, 1., 0])

    M, z0, d = first_look(w, X, r), height(w), r.normal(0, 1, 2)
    d, turned = d / np.linalg.norm(d) * pushed, r.uniform(-.7, .7) if pushed else 0
    if M is None:
        return "no place"
    R, R0 = turn_z(M["angle"] + np.pi / 2) @ DOWN, w.pose()[1]
    if np.trace((turn_z(np.pi) @ R) @ R0.T) > np.trace(R @ R0.T):
        R = turn_z(np.pi) @ R
    w.grip = 255 * min(1, M["opening"] / .08)
    w.move(M["p"] + [0, 0, .14], R, .5)
    w.step(.1)
    if pushed:
        push(w, d, turned)

    if mode == "blind":
        w.move(M["p"], R, .25)
    else:
        h, T, missed = .14, dict(a=0., t=np.zeros(2), sure=pushed == 0), 0
        for k in range(50):
            s = follow(w, X, M, T, r)
            if s is None:
                missed += 1
                if missed > 8:
                    return "lost sight"
                small_step(w, w.pose()[0] + [0, 0, .03], w.pose()[1])      # go back a little, and look again
                continue
            T, angle, seen, Rb = s
            error = seen - (tip + h * forward)                     # where is it, and where should it be?
            Rn, side = w.pose()[1], Rb @ close
            turn = (angle - np.arctan2(side[1], side[0]) + np.pi / 2) % np.pi - np.pi / 2
            sideways = np.linalg.norm(error - forward * (error @ forward))
            if say:
                print(f"look {k + 1:2d}: the error is {sideways * 1000:5.1f} mm, {np.degrees(abs(turn)):3.0f} degrees")
            small_step(w, w.pose()[0] + .85 * Rn @ X[0] @ error, turn_z(.85 * turn) @ Rn)      # the error tells the arm how to move
            if sideways < .005 and abs(turn) < .08 and abs(error @ forward) < .02:
                if h <= .085:
                    break
                h = max(.085, h - .02)                             # good. Now a little closer
        else:
            return "never ready"
        w.step(.1)
        s = follow(w, X, M, T, r)
        seen, Rn = s[2] if s else seen, w.pose()[1]
        w.move(w.pose()[0] + Rn @ X[0] @ (seen - tip), Rn, .3)     # the last centimetres: the camera is too close to see anything
        R = Rn
    w.step(.15)
    w.grip = 0
    w.step(.45)
    w.move(w.pose()[0] + [0, 0, .2], R, .35)
    w.step(.5)
    return "in the hand" if height(w) - z0 > .1 else "lost"


def many(mode, pushed, degrees, mm, places):
    with Pool() as pool:
        R = pool.map(trial, [(name, s, mode, pushed, degrees, mm) for s in range(places) for name in NAMES], chunksize=2)
    return f"{R.count('in the hand') / len(R) * 100:3.0f} % of {len(R)}"


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "degrees":
        for deg in (0, 1, 2, 3, 5, 8):
            print(f"the camera is turned by {deg} degrees:", many("blind", 0, deg, 0, 3), flush=True)
    elif what == "test":
        c = {"push": (.05, 0, 0), "camera": (0, 5, 20)}.get(sys.argv[2] if len(sys.argv) > 2 else "", (0, 0, 0))
        print("look once:       ", many("blind", *c, 2), flush=True)
        print("look all the time:", many("servo", *c, 2))
    else:
        mug = "Cole_Hardware_Mug_Classic_Blue"
        print("pushed 5 cm, look once:", trial((mug, 0, "blind", .05, 0, 0)))
        print("pushed 5 cm, look all the time:", trial((mug, 0, "servo", .05, 0, 0), True))
