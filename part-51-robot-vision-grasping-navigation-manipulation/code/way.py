"""From the map to a way: everything that stands on the floor is a wall, and every wall gets thicker. Then the shortest way (A*).

    python way.py                   # to the blue cup, saves way.png
    python way.py -1.5 -1.1 0.8     # to another place in the office (see map_words.py)

The map: 434,164 points from a real office, TUM RGB-D data set, freiburg3_long_office_household (CC BY 4.0).
"""
import heapq, json, os, sys
import cv2
import numpy as np

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "office")
CELL = .05                                                         # one field of the plan = 5 cm
X0, Y0, W, H = -4.2, -3.2, 130, 110
ROBOT = .20                                                        # the robot is round, 20 cm from the middle to the edge


def plan_of_the_floor():
    D = np.load(os.path.join(FOLDER, "map.npz"))
    Q = D["place_mm"] / 1000.
    i, j = ((Q[:, 0] - X0) / CELL).astype(int), ((Q[:, 1] - Y0) / CELL).astype(int)
    k = (i >= 0) & (i < W) & (j >= 0) & (j < H)
    things, floor = np.zeros((H, W), int), np.zeros((H, W), int)
    a = k & (Q[:, 2] > .08) & (Q[:, 2] < 1.3)                      # from 8 cm to 1.3 m: the robot would touch it
    b = k & (Q[:, 2] < .05)
    np.add.at(things, (j[a], i[a]), 1)
    np.add.at(floor, (j[b], i[b]), 1)
    wall = (things >= 6).astype(np.uint8)
    free = cv2.morphologyEx((floor >= 2).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5)))
    for c in D["camera"]:                                          # a human has walked here with the camera, so it's free
        cv2.circle(free, (int((c[0] - X0) / CELL), int((c[1] - Y0) / CELL)), 6, 1, -1)
    free = free * (1 - wall)
    n = int(np.ceil(ROBOT / CELL))
    thick = cv2.dilate(wall, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * n + 1, 2 * n + 1)))      # now the robot is only a point
    return wall, free, thick, (free > 0) & (thick == 0)


def shortest(ok, start, goal):
    """A*: always go on from the field where the way so far, plus the straight line to the goal, is shortest"""
    open_, cost, before = [(0, start)], {start: 0}, {}
    while open_:
        _, c = heapq.heappop(open_)
        if c == goal:
            way = [goal]
            while way[-1] != start:
                way.append(before[way[-1]])
            return way[::-1], cost[goal] * CELL
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                q = (c[0] + dy, c[1] + dx)
                if (dx or dy) and 0 <= q[0] < H and 0 <= q[1] < W and ok[q]:
                    v = cost[c] + np.hypot(dx, dy)
                    if v < cost.get(q, 1e9):
                        cost[q], before[q] = v, c
                        heapq.heappush(open_, (v + np.hypot(q[0] - goal[0], q[1] - goal[1]), q))
    return None, None


def field(p):
    return int((p[1] - Y0) / CELL), int((p[0] - X0) / CELL)


if __name__ == "__main__":
    thing = np.array([float(v) for v in sys.argv[1:4]]) if len(sys.argv) > 3 else np.array(json.load(open(os.path.join(FOLDER, "cup.json")))["blue_cup"])
    wall, free, thick, ok = plan_of_the_floor()
    cells = np.argwhere(ok)
    here = field((.9, -.9))
    here = tuple(cells[np.hypot(cells[:, 0] - here[0], cells[:, 1] - here[1]).argmin()])
    # where can the robot stand? The arm reaches from 50 to 80 cm
    place = np.stack([cells[:, 1] * CELL + X0 + CELL / 2, cells[:, 0] * CELL + Y0 + CELL / 2], 1)
    far = np.hypot(*(place - thing[:2]).T)
    stand = place[(far > .5) & (far < .8)]
    best = None
    for s in stand[::2]:
        way, length = shortest(ok, here, field(s))
        if way and (best is None or length < best[1]):
            best = (way, length, s)
    if best is None:
        sys.exit("there's no way to this place")
    way, length, s = best
    print(f"{ok.sum()} free fields. The robot can stand at {len(stand)} places near the thing.")
    print(f"It goes to {s.round(2)}, and the way is {length:.1f} metres long.")
    I = np.full((H, W, 3), 25, np.uint8)
    I[free > 0], I[thick > 0], I[wall > 0] = (95, 95, 95), (40, 40, 110), (60, 120, 255)
    I = cv2.resize(I, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
    cv2.polylines(I, [np.array([[c[1] * 8 + 4, c[0] * 8 + 4] for c in way])], False, (80, 230, 120), 6)
    u = field(thing)
    cv2.circle(I, (u[1] * 8 + 4, u[0] * 8 + 4), 12, (60, 210, 255), -1)
    cv2.imwrite("way.png", I[::-1])
    print("the picture: way.png")
