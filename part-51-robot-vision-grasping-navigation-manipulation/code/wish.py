"""You say what you want, and the robot puts it into the green box. 100 wishes, six random things on the table every time.

A camera on the wall reads the words (OWLv2), the camera in the hand finds the place for the fingers,
and if it slips, the robot looks again, up to three times.

    python wish.py 7                       # wish number 7, saves wish.png
    python wish.py all                     # 100 wishes, about half an hour

Needs: pip install torch transformers
"""
import json, os, sys
import cv2
import numpy as np
from robot_world import World, SIZE, DOWN, grab, mj
from grasp import height_map, plan, to_world, CELL, N
from word_to_grasp import Detector

HERE = os.path.dirname(os.path.abspath(__file__))
SAY = json.load(open(os.path.join(HERE, "..", "data", "names.json")))      # how a human would call these things
MIDDLE, BOX = (.5, 0), np.array([.38, .43])
ABOVE = np.array([.44, -.015, .5])


def room(spec):
    """a second camera on the wall, and a green box"""
    eye, target = np.array([1.12, -.28, .56]), np.array([.47, .0, .03])
    z = (eye - target) / np.linalg.norm(eye - target)
    x = np.cross([0, 0, 1.], z)
    x /= np.linalg.norm(x)
    spec.worldbody.add_camera(name="wall", pos=eye, xyaxes=[*x, *np.cross(z, x)], fovy=46)
    for a, b, h, dx, dy in ((.11, .13, .004, 0, 0), (.11, .004, .05, 0, .13), (.11, .004, .05, 0, -.13), (.004, .13, .05, .11, 0), (.004, .13, .05, -.11, 0)):
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[a, b, h], pos=[BOX[0] + dx, BOX[1] + dy, h], rgba=[.18, .49, .36, 1])


def six_things(r, pool):
    """six random things that don't touch each other"""
    for _ in range(50):
        names, places = list(r.choice(pool, 6, replace=False)), []
        for n in names:
            size = max(SIZE[n][:2]) / 2
            for _ in range(200):
                x, y = .5 + r.uniform(-.15, .15), r.uniform(-.24, .2)
                if all(np.hypot(x - a, y - b) > max(size + q, .11) + .005 for a, b, q in places):
                    places.append((x, y, size))
                    break
            else:
                break
        if len(places) == 6:
            return names, places


def wish(detector, number, say=False):
    r = np.random.default_rng([number, 2027])
    names, places = six_things(r, [n for n in SAY if max(SIZE[n][:2]) < .21])
    w = World(names, extra=room)
    for i, (x, y, _) in enumerate(places):
        w.put(i, x, y, .015, r.uniform(0, 6.28))
    w.step(1.)
    w.move(ABOVE, DOWN, .8)
    w.step(.4)
    goal, tried = int(r.integers(0, 6)), []
    words = SAY[names[goal]]
    for k in range(3):
        _, depth = w.look(noise=r)
        H = height_map(w.points(depth), MIDDLE)                    # from above: for the fingers
        picture, far = w.look("wall", noise=r)                     # from the side: for the words
        box = detector(picture, words)
        if say and k == 0:
            print(f"'{words}, please.'  The detector: {detector.score:.2f}")
            I = picture[:, :, ::-1].copy()
            cv2.rectangle(I, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (80, 230, 120), 3)
            cv2.imwrite("wish.png", I)
        x0, y0, x1, y1 = [int(round(v)) for v in box]
        dx, dy = (x1 - x0) * .12, (y1 - y0) * .12
        q = w.points(far, w.camera_pose("wall"))[int(max(0, y0 + dy)):int(max(1, y1 - dy)), int(max(0, x0 + dx)):int(max(1, x1 - dx))].reshape(-1, 3)
        q = q[(q[:, 2] > .008) & (q[:, 2] < .3) & (q[:, 0] > .25) & (q[:, 0] < .75) & (q[:, 1] < .3)]
        if len(q) < 20:
            return "nothing there"
        # from above there are several hills on the table. Take the one under these points
        n, hills = cv2.connectedComponents(cv2.morphologyEx((H > .008).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3))))
        u, v = ((q[:, 0] - MIDDLE[0]) / CELL + N / 2).astype(int), ((q[:, 1] - MIDDLE[1]) / CELL + N / 2).astype(int)
        inside = (u >= 0) & (u < N) & (v >= 0) & (v < N)
        count = np.bincount(hills[v[inside], u[inside]], minlength=n)
        count[0] = 0
        if n < 2 or count.max() < 10:
            return "nothing there"
        hill = hills == count.argmax()
        ys, xs = np.nonzero(hill)
        centre = np.array([(xs.mean() - N / 2) * CELL + MIDDLE[0], (ys.mean() - N / 2) * CELL + MIDDLE[1]])
        found = int(np.argmin([np.linalg.norm(w.d.xpos[b][:2] - centre) for b in w.body]))      # only to check the answer
        G = [g for g in plan(H, hill) if all(np.linalg.norm((to_world(g, MIDDLE) - p)[:2]) > .012 or abs(((g[3] - t + np.pi / 2) % np.pi) - np.pi / 2) > .3 for p, t in tried)]
        if not G:
            return "no place for the fingers"
        p = to_world(G[0], MIDDLE)
        p[2] = max(p[2], .004)
        tried.append((p, G[0][3]))
        z = w.d.xpos[w.body[found]][2]
        grab(w, p, G[0][3], G[0][4], lift=max(.2, .27 - p[2]))
        if w.d.xpos[w.body[found]][2] - z > .1:                    # it's in the hand: over to the box
            R = w.pose()[1]
            w.move(np.array([*BOX, p[2] + .2]), R, .45)
            w.step(.2)
            w.move(np.array([*BOX, p[2] + .06]), R, .3)
            w.grip = 255
            w.step(.4)
            w.move(np.array([*BOX, p[2] + .25]), R, .5)
            w.step(.3)
            x, y, _ = w.d.xpos[w.body[found]]
            if abs(x - BOX[0]) < .11 and abs(y - BOX[1]) < .13:
                return "right" if found == goal else "wrong thing"
            return "lost on the way"
        w.grip = 255
        w.step(.2)
        w.move(ABOVE, DOWN, .8)
        w.step(.3)
    return "slipped three times"


if __name__ == "__main__":
    detector = Detector()
    if len(sys.argv) > 1 and sys.argv[1] == "all":
        R = []
        for number in range(100):
            R.append(wish(detector, number))
            print(number, R[-1], flush=True)
        print({k: R.count(k) for k in sorted(set(R))})
    else:
        print("->", wish(detector, int(sys.argv[1]) if len(sys.argv) > 1 else 7, True), " (the picture: wish.png)")
