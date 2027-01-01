"""A small robot drives 70 metres through a warehouse. Where does it think it is?

Two answers:  1. it only counts how often its wheels turn (every step and every curve has a tiny mistake)
              2. it also has a laser, draws a map while it drives, and asks: does what I see fit my map?
The second way is called SLAM: simultaneous localization and mapping.

How to run it:   python slam.py                (about 20 seconds; it saves the map as ../data/out/map.png)
What you should see: at the end, the wheels are wrong by almost five metres, and with the map it's ten centimetres.
"""
import os

import cv2
import numpy as np

CELL = 0.05                                           # one square of the map is 5 cm wide
WIDTH, HEIGHT = 20.0, 14.0                            # the hall, in metres


def warehouse():
    """The real hall: True means that something stands there. Two rows of shelves, a few boxes, four walls."""
    hall = np.zeros((int(HEIGHT / CELL), int(WIDTH / CELL)), bool)
    hall[[0, 1, -1, -2]] = True
    hall[:, [0, 1, -1, -2]] = True
    shelves = [(x - .5, y, x + .5, y + 3) for x in (4, 8, 12, 16) for y in (3, 8)]
    boxes = [(1, 12.2, 2.4, 13.2), (17, .6, 18.4, 1.4), (9.5, 12.8, 11, 13.4), (18.8, 6, 19.4, 7.8), (.6, 6, 1.1, 7.3)]
    for x0, y0, x1, y1 in shelves + boxes:
        hall[int(y0 / CELL):int(y1 / CELL), int(x0 / CELL):int(x1 / CELL)] = True
    return hall


def laser(hall, pose, rng, rays=180, reach=9.0):
    """Turns once and measures in 180 directions how far away the next thing is. 2 cm of noise."""
    angles = pose[2] + np.linspace(-np.pi, np.pi, rays, endpoint=False)
    steps = np.arange(.1, reach, CELL / 2)
    x = pose[0] + np.outer(np.cos(angles), steps)
    y = pose[1] + np.outer(np.sin(angles), steps)
    i = np.clip((y / CELL).astype(int), 0, hall.shape[0] - 1)
    j = np.clip((x / CELL).astype(int), 0, hall.shape[1] - 1)
    hit = hall[i, j]
    seen = hit.any(1)
    distance = np.full(rays, reach)
    distance[seen] = steps[hit.argmax(1)[seen]]
    return distance + rng.normal(0, .02, rays) * seen, seen


def route():
    """The way of the robot: one point every 10 cm, with the direction in which it looks."""
    corners = [(2, 2), (6, 2), (6, 11.7), (10, 11.7), (10, 2), (14, 2), (14, 11.7), (18, 11.5), (18, 2.2), (14, 1.9), (8, 1.8), (2, 2)]
    points = []
    for a, b in zip(corners[:-1], corners[1:]):
        a, b = np.array(a, float), np.array(b, float)
        n = int(np.linalg.norm(b - a) / .1)
        points += [a + (b - a) * k / n for k in range(n)]
    points = np.array(points)
    smooth = np.ones(9) / 9                            # round curves
    points = np.stack([np.convolve(np.pad(points[:, i], 4, "edge"), smooth, "valid") for i in (0, 1)], 1)
    step = np.diff(points, axis=0, append=points[-1:] + (points[-1:] - points[-2:-1]))
    return np.c_[points, np.unwrap(np.arctan2(step[:, 1], step[:, 0]))]


def drive(seed):
    """Drives the whole way. Gives back the true way, the way from the wheels, the way with the map, and the map."""
    rng = np.random.default_rng(seed)
    hall, truth = warehouse(), route()
    belief = np.zeros(hall.shape, np.float32)          # the map: below zero means free, above zero means: here is something
    wheels, with_map = truth[0].copy(), truth[0].copy()
    way_wheels, way_map = [wheels.copy()], [with_map.copy()]

    def draw(pose, distance, seen):
        """Draws what the laser has seen into the map, from the place where the robot thinks it is."""
        angles = pose[2] + np.linspace(-np.pi, np.pi, len(distance), endpoint=False)
        start = (int(pose[0] / CELL), int(pose[1] / CELL))
        ends = np.stack([(pose[0] + np.cos(angles) * distance) / CELL, (pose[1] + np.sin(angles) * distance) / CELL], 1).astype(int)
        free = np.zeros(hall.shape, np.uint8)
        for end in ends:
            cv2.line(free, start, tuple(int(v) for v in end), 1, 1)
        belief[free > 0] -= .35
        ends = ends[seen]
        ends = ends[(ends[:, 0] >= 0) & (ends[:, 1] >= 0) & (ends[:, 0] < hall.shape[1]) & (ends[:, 1] < hall.shape[0])]
        belief[ends[:, 1], ends[:, 0]] += 1.4
        np.clip(belief, -4, 6, out=belief)

    draw(with_map, *laser(hall, truth[0], rng))
    for k in range(1, len(truth)):
        # 1. the wheels: 1.2 % too long, a little noise, and a tiny drift in every curve
        step = np.hypot(*(truth[k, :2] - truth[k - 1, :2])) * (1 + .012 + rng.normal(0, .02))
        turn = (truth[k, 2] - truth[k - 1, 2]) * (1 + rng.normal(0, .02)) + .0007 + rng.normal(0, .002)
        for pose in (wheels, with_map):
            pose[2] += turn
            pose[0] += step * np.cos(pose[2])
            pose[1] += step * np.sin(pose[2])
        # 2. every 30 cm, the laser: try small steps in all directions until the picture fits the map best
        if k % 3 == 0:
            distance, seen = laser(hall, truth[k], rng)
            soft = cv2.GaussianBlur((belief > 1.).astype(np.float32), (0, 0), 1.6)
            angles = np.linspace(-np.pi, np.pi, len(distance), endpoint=False)

            def fit(pose):
                """How many of the laser points land on something that is already in the map?"""
                x = ((pose[0] + np.cos(pose[2] + angles[seen]) * distance[seen]) / CELL).astype(int)
                y = ((pose[1] + np.sin(pose[2] + angles[seen]) * distance[seen]) / CELL).astype(int)
                inside = (x >= 0) & (y >= 0) & (x < hall.shape[1]) & (y < hall.shape[0])
                return soft[y[inside], x[inside]].sum()

            best, best_fit = with_map.copy(), fit(with_map)
            for metres, radians in ((.10, .04), (.05, .02), (.025, .01), (.0125, .004)):
                better, tries = True, 0
                while better and tries < 12:
                    better, tries, centre = False, tries + 1, best.copy()
                    for a in (-1, 0, 1):
                        for b in (-1, 0, 1):
                            for c in (-1, 0, 1):
                                pose = centre + [a * metres, b * metres, c * radians]
                                value = fit(pose)
                                if value > best_fit + 1e-3:
                                    best, best_fit, better = pose, value, True
            with_map[:] = best
            draw(with_map, distance, seen)
        way_wheels.append(wheels.copy())
        way_map.append(with_map.copy())
    return truth, np.array(way_wheels), np.array(way_map), belief


if __name__ == "__main__":
    for seed in range(3):
        truth, way_wheels, way_map, belief = drive(seed)
        wrong = [np.hypot(*(way - truth)[-1, :2]) for way in (way_wheels, way_map)]
        print(f"drive {seed + 1}: {len(truth) / 10:.0f} m. At the end, the wheels are wrong by {wrong[0]:.1f} m, with the map by {wrong[1] * 100:.0f} cm")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "out")
    os.makedirs(out, exist_ok=True)
    picture = np.clip(128 + belief * 28, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out, "map.png"), cv2.flip(cv2.resize(picture, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST), 0))
