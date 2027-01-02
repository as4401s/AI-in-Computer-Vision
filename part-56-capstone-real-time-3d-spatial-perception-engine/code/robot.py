"""robot.py : the arm knows its own shape. Seven angles in, and out comes where every part of the arm is, in metres.

The shape is the Franka Emika Panda of the MuJoCo Menagerie (Apache 2.0), as points on its surface: data/arm.npz
"""
from pathlib import Path

import numpy as np

ARM = np.load(Path(__file__).resolve().parent.parent / "data" / "arm.npz", allow_pickle=False)
NAMES, PARENT = [str(n) for n in ARM["names"]], [str(n) for n in ARM["parents"]]
WAITING = np.array([0, -.9, 0, -2.6, 0, 1.75, np.pi / 4])                     # the arm waits like this while the photos are taken


def turn_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])


def parts(angles, finger=.04):
    """Every part hangs on the part before it. So we go from the foot to the hand."""
    place = {"world": np.eye(4)}
    for name, parent, fixed in zip(NAMES, PARENT, ARM["fixed"]):
        move = np.eye(4)
        if name.startswith("link") and name != "link0":
            move = turn_z(angles[int(name[4:]) - 1])
        if "finger" in name:
            move[1, 3] = finger
        place[name] = place.get(parent, np.eye(4)) @ fixed @ move
    return place


def surface(angles, finger=.04, without=()):
    """Points on the whole arm."""
    place, out = parts(angles, finger), []
    for i, name in enumerate(NAMES):
        p = ARM["points"][ARM["owner"] == i]
        if len(p) and name not in without:
            out.append(p @ place[name][:3, :3].T + place[name][:3, 3])
    return np.concatenate(out)


TIP = .1034                                                                    # from the hand to the point between the two fingers
DOWN = np.diag([1., -1, -1])                                                   # the hand looks down at the table
LOW = np.array([-2.9, -1.76, -2.9, -3.07, -2.9, -.02, -2.9])                   # the joints can't turn farther than this
HIGH = np.array([2.9, 1.76, 2.9, -.07, 2.9, 3.75, 2.9])


def hand(angles):
    """Where is the point between the fingers, and how is the hand turned?"""
    place = parts(angles)["hand"]
    return place[:3, 3] + place[:3, 2] * TIP, place[:3, :3]


def reach(goal, turn, angles, tries=40):
    """Inverse kinematics: which seven angles bring the fingers to the goal? We try small changes, and follow the ones that help."""
    q = angles.copy()
    for _ in range(tries):
        p, R = hand(q)
        E = turn @ R.T
        miss = np.r_[goal - p, .5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])]
        if np.linalg.norm(miss[:3]) < 3e-4 and np.linalg.norm(miss[3:]) < 2e-3:
            break
        J = np.zeros((6, 7))
        for k in range(7):                                                     # turn every joint a tiny bit: what does the hand do?
            d = q.copy()
            d[k] += 1e-4
            p2, R2 = hand(d)
            E = R2 @ R.T
            J[:, k] = np.r_[p2 - p, .5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])] / 1e-4
        JJ = J @ J.T + 1e-4 * np.eye(6)
        step = J.T @ np.linalg.solve(JJ, miss) + (np.eye(7) - J.T @ np.linalg.solve(JJ, J)) @ (WAITING - q) * .05
        q = np.clip(q + np.clip(step, -.2, .2), LOW, HIGH)
    return q, np.linalg.norm(goal - hand(q)[0])


def way(start, goal, height, tall, angles=WAITING, pictures=25):
    """Pick something up at start, carry it over at this height, and put it down at goal.
    start, goal: the middle of the underside. height: how high is the underside while it travels? tall: how tall is the thing?
    Every row: 7 angles, and then the place of the thing (x, y, z), 25 rows for every second."""
    up = np.array([0, 0, 1.])
    grip, start, goal = (tall - .03) * up, np.asarray(start, float), np.asarray(goal, float)
    high = lambda p: np.array([p[0], p[1], height])
    plan = [(high(start), 0, 1.6), (start, 0, 1.4), (None, 0, .5), (high(start), 1, 1.3), (high(goal), 1, 3.0),
            (goal + .035 * up, 1, 1.5), (None, 1, .5), (high(goal), 0, 1.2)]
    at, R0 = hand(angles)
    rows, q, thing, first = [], angles.copy(), np.array(start, float), round(1.6 * pictures)
    E = DOWN @ R0.T
    a = np.arccos(np.clip((np.trace(E) - 1) / 2, -1, 1))
    axis = np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]]) / max(1e-9, 2 * np.sin(a))
    for goal_, held, seconds in plan:
        n = round(seconds * pictures)
        for i in range(1, n + 1):
            if goal_ is not None:
                u = i / n
                p = at + (goal_ + grip - at) * u * u * (3 - 2 * u)             # a soft start and a soft stop
                k = min(1, (len(rows) + 1) / first) * a                        # during the first part, the hand turns until it looks down
                S = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
                turn = (np.eye(3) + np.sin(k) * S + (1 - np.cos(k)) * S @ S) @ R0
                q, miss = reach(p, turn, q)
                if miss > .005:
                    return None                                                # the arm can't reach this far
                if held:
                    thing = p - grip
            rows.append(np.r_[q, thing])
        at = at if goal_ is None else goal_ + grip
    return np.array(rows)
