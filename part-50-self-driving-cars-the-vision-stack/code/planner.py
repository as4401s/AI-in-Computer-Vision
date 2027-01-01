"""A tiny street and a tiny planner: 36 possible ways, one cost for each of them, and the cheapest way wins.

How to run it:   python planner.py            one street, step by step (the one from the video)
                 python planner.py 1000       one thousand streets, three planners (about 5 minutes)
What you need:   only NumPy
What you should see: 396, 118 and 20 crashes in 1,000 streets.

Everything is in metres and seconds. x goes along the road, y goes to the left.
Our lane is y = 0, the other lane is y = 3.5, and parked vans stand at y = -2.9.
"""
import sys

import numpy as np

STEP = 0.1                                            # one step of the simulation, in seconds
HORIZON = 30                                          # the planner looks 30 steps ahead: 3 seconds
SPEED = 13.9                                          # 50 km/h
CAR_LENGTH, CAR_WIDTH = 4.5, 1.8
PLACES = np.array([-0.5, 0, 0.6, 1.2, 2.2, 3.5])      # six places on the road: how far to the left?
PEDALS = np.array([1.5, 0, -1.5, -3, -5, -8.0])       # six ways to use the pedals: metres per second, per second
SIZE = {"person": (0.6, 0.6), "car": (4.5, 1.8), "bike": (1.8, 0.7), "van": (5.5, 2.0)}


def make_street(r):
    """Everybody on the street: what it is, where it starts, how it moves, and when it starts to move."""
    street, vans, x = [], [], r.uniform(20, 40)
    while x < 170:
        if r.random() < 0.55:
            vans.append(x)
        x += r.uniform(7.5, 16)
    for v in vans:
        street.append(dict(k="van", x=v, y=-2.9, vx=0, vy=0, t0=0))
    for _ in range(r.integers(1, 4)):
        k = r.choice(["cross_r", "cross_l", "lead", "oncoming", "bike", "behind"], p=[0.2, 0.15, 0.2, 0.2, 0.1, 0.15])
        if k == "cross_r":                            # somebody crosses the road from the right
            px = r.uniform(40, 130)
            s = r.uniform(1.0, 2.2)
            street.append(dict(k="person", x=px, y=-5.5, vx=0, vy=s, t0=max(0, px / SPEED - r.uniform(1.5, 5) - 1.5)))
        if k == "cross_l":                            # ... or from the left
            px = r.uniform(40, 130)
            s = r.uniform(1.0, 2.2)
            street.append(dict(k="person", x=px, y=7.0, vx=0, vy=-s, t0=max(0, px / SPEED - r.uniform(2, 6) - 1.5)))
        if k == "behind" and vans:                    # somebody steps out from behind a parked van
            v = vans[r.integers(len(vans))]
            s = r.uniform(1.5, 2.6)
            street.append(dict(k="person", x=v + r.uniform(3.3, 4.2), y=-4.6, vx=0, vy=s,
                               t0=max(0, (v + 3) / SPEED - r.uniform(1.6, 3.5) - 1.0)))
        if k == "lead" and not any(a["k"] == "car" and a["y"] == 0 for a in street):   # a car in front that may brake
            street.append(dict(k="car", x=r.uniform(18, 45), y=0, vx=r.uniform(9, 14), vy=0, t0=0,
                               brake=r.uniform(1, 7) if r.random() < 0.6 else 99, dec=r.uniform(3, 7)))
        if k == "oncoming":
            street.append(dict(k="car", x=r.uniform(60, 260), y=3.5, vx=-r.uniform(9, 14), vy=0, t0=0))
        if k == "bike":
            street.append(dict(k="bike", x=r.uniform(20, 60), y=-1.1, vx=r.uniform(3.5, 6), vy=0, t0=0))
    return street


def start(street):
    """The first state of everybody: place and speed."""
    return np.array([[a["x"], a["y"], 0, 0] if a["t0"] > 0 or a["k"] == "van" else [a["x"], a["y"], a["vx"], a["vy"]]
                     for a in street], float).reshape(-1, 4)


def move(street, state, t):
    """Moves everybody by one step."""
    for a, s in zip(street, state):
        if t < a["t0"]:
            s[2:] = 0
            continue
        if a["k"] == "van":
            continue
        if "brake" in a:
            s[2] = a["vx"] if t < a["brake"] else max(0, s[2] - a["dec"] * STEP)
        else:
            s[2:] = a["vx"], a["vy"]
        s[0] += s[2] * STEP
        s[1] += s[3] * STEP


def who_is_seen(street, state, x, y):
    """No camera looks through a van: is there a van on the line from our camera to the person?"""
    vans = [i for i, a in enumerate(street) if a["k"] == "van"]
    seen = np.ones(len(street), bool)
    eye = np.array([x + 1.5, y])
    for i, a in enumerate(street):
        if a["k"] != "person":
            continue
        line = eye + np.linspace(0, 1, 60)[:, None] * (state[i, :2] - eye)
        for v in vans:
            if ((abs(line[:, 0] - state[v, 0]) < 2.75) & (abs(line[:, 1] - state[v, 1]) < 1.0)).any():
                seen[i] = False
    return seen


def all_ways(x, y, v):
    """36 ways of 3 seconds: six places times six ways to use the pedals."""
    t = np.arange(1, HORIZON + 1) * STEP
    u = np.clip(t / 2.2, 0, 1)
    soft = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5     # goes softly from 0 to 1
    side = y + (PLACES[:, None] - y) * soft
    speed = np.clip(v + PEDALS[:, None] * t, 0, 15.0)
    ahead = x + np.cumsum(speed, 1) * STEP
    return np.repeat(ahead[None], 6, 0), np.repeat(side[:, None], 6, 1), speed


def free_space(x, y, ax, ay, kind):
    """The free space between our car and somebody, in metres. 0 means, we touch."""
    length, width = SIZE[kind]
    dx = np.maximum(0, abs(x - ax) - (CAR_LENGTH + length) / 2)
    dy = np.maximum(0, abs(y - ay) - (CAR_WIDTH + width) / 2)
    return np.hypot(dx, dy)


def what_does_it_cost(x, y, v, street, state, seen, predict, top_speed):
    """The heart of the planner: one number for each of the 36 ways."""
    X, Y, speed = all_ways(x, y, v)
    t = np.arange(1, HORIZON + 1) * STEP
    hit, closest = np.full((6, 6), 99.0), np.full((6, 6), 99.0)
    for a, s, o in zip(street, state, seen):
        if not o:
            continue                                  # what we don't see, we can't plan for
        future_x, future_y = (s[0] + s[2] * t, s[1] + s[3] * t) if predict else (s[0], s[1])
        g = free_space(X, Y, future_x, future_y, a["k"])
        touch = g <= 0.15
        hit = np.minimum(hit, np.where(touch.any(-1), touch.argmax(-1) * STEP, 99.0))
        closest = np.minimum(closest, g.min(-1))
    crash = np.where(hit < 90, 1000 * (1.2 - hit / 3), 0)          # we hit somebody: about 1,000 points
    near = 40 * np.clip(1 - closest, 0, 1)                         # closer than one metre: up to 40
    rough = 0.6 * PEDALS[None] ** 2                                # hard braking is not nice
    lane = 6 * abs(PLACES)[:, None]                                # leaving the middle of the lane costs a little
    slow = 3 * np.maximum(0, top_speed - speed.mean(-1))[None]     # and so does being slow
    fast = 30 * np.maximum(0, speed[:, -1] - top_speed)[None]      # too fast is not allowed
    return crash + near + lane + slow + rough + fast


def drive(street, predict=True, careful=False, show=False, seconds=14.0):
    """Drives through one street. Five times in every second, the planner starts again from the beginning."""
    state = start(street)
    x = y = place = pedal = sideways = 0.0
    v = SPEED
    for n in range(int(seconds / STEP)):
        t = n * STEP
        if n % 2 == 0:
            seen, top_speed = who_is_seen(street, state, x, y), SPEED
            if careful and any(a["k"] == "van" and -2 < s[0] - x < 22 for a, s in zip(street, state)):
                top_speed = 8.3                       # where we can't see, we drive slowly: 30 km/h next to vans
            cost = what_does_it_cost(x, y, v, street, state, seen, predict, top_speed)
            i, j = np.unravel_index(cost.argmin(), cost.shape)
            place, pedal = PLACES[i], PEDALS[j]
            if show and n % 4 == 2 and t < 6:
                c = cost.round().astype(int)
                print(f"{t:3.1f} s  {v * 3.6:3.0f} km/h   drive on {c[1, 1]:4d}   brake softly {c[1, 2]:4d}   "
                      f"go around {c[5, 1]:4d}   firm brake {c[1, 3]:3d}   full stop {c[1, 5]:3d}   -> the cheapest: {c[i, j]}")
        v = float(np.clip(v + pedal * STEP, 0, 15))
        x += v * STEP
        wish = np.clip((place - y) * 0.9, -1.8, 1.8) * min(1, v / 5)
        sideways += np.clip(wish - sideways, -0.25, 0.25)
        y += sideways * STEP
        move(street, state, t)
        for a, s in zip(street, state):
            if free_space(x, y, s[0], s[1], a["k"]) <= 0:
                from_behind = a["k"] != "van" and s[0] < x - 2 and s[2] > v
                if v > 0.5 and not from_behind:
                    return "hit a " + a["k"]
        if x > 175:
            break
    return "ok"


def street_of_the_video():
    """Somebody walks onto the road, and another car is coming."""
    vans = [dict(k="van", x=x, y=-2.9, vx=0, vy=0, t0=0) for x in (14, 24, 84, 100, 112)]
    return vans + [dict(k="person", x=58.0, y=-5.5, vx=0, vy=1.35, t0=0.9),
                   dict(k="car", x=118.0, y=3.5, vx=-12.0, vy=0, t0=0)]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("result:", drive(street_of_the_video(), show=True))
    else:
        n = int(sys.argv[1])
        for name, how in (("everybody stands still", dict(predict=False)),
                          ("with prediction", dict(predict=True)),
                          ("with prediction, and slower next to vans", dict(predict=True, careful=True))):
            crashes = sum(drive(make_street(np.random.default_rng([seed, i])), **how) != "ok"
                          for seed in (0, 1) for i in range(n // 2))
            print(f"{name}: {crashes} crashes in {n // 2 * 2} streets", flush=True)
