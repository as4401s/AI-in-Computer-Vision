"""Our own small robot world: a hand that moves over a table, three cups and a bin. 1 unit in here is 30 cm on the table.

There is no real physics. The rules are simple:
  * The hand moves at most 3.6 cm in one step.
  * If the fingers close around a cup (less than 1.65 cm away from its middle), the cup hangs in the hand.
  * If the open hand goes down next to a cup and touches it, the cup falls over, and the try is over.
  * If the fingers open above the bin, the cup is in the bin.
"""
import numpy as np

NAMES = ["red", "blue", "yellow"]
GRASP = .2                                                     # height of the hand when it grasps a cup


def layout(rng):
    """Random places for the cups and the bin, far enough from each other, and near enough to the arm."""
    while True:
        bin_ = np.array([rng.uniform(.85, 1.3), rng.uniform(-.62, -.35)])
        cups = np.stack([[rng.uniform(-.1, 1.45), rng.uniform(.02, .78)] for _ in range(3)])
        if min(np.hypot(*(cups[i] - cups[j])) for i in range(3) for j in range(i)) < .5:
            continue
        if min(max(abs(cups[i][0] - bin_[0]) - .3, abs(cups[i][1] - bin_[1]) - .27) for i in range(3)) < .22:
            continue
        if max(np.hypot(cups[i][0] + .75, cups[i][1] + .35) for i in range(3)) > 2.0 or np.hypot(bin_[0] + .75, bin_[1] + .35) > 2.05:
            continue
        return cups, bin_


class World:
    def __init__(self, rng):
        self.cups, self.bin = layout(rng)
        self.height, self.fallen, self.turn = np.zeros(3), np.zeros(3), rng.uniform(-1.2, 1.2, 3)
        self.hand = np.array([rng.uniform(.1, .7), rng.uniform(.85, 1.1), rng.uniform(-.3, .2)])          # x, height, z
        self.open, self.held, self.done = 1.0, None, None

    def step(self, target, grip):
        """target: where the hand should go. grip: 1 = open, 0 = closed."""
        way = np.asarray(target) - self.hand
        self.hand = self.hand + way * min(1, .12 / max(np.linalg.norm(way), 1e-9))
        self.hand[1] = max(self.hand[1], .12)
        before, self.open = self.open, float(np.clip(self.open + np.clip(grip - self.open, -.5, .5), 0, 1))
        far = np.hypot(self.cups[:, 0] - self.hand[0], self.cups[:, 1] - self.hand[2])
        for i in range(3):                                     # does the hand hit a cup?
            if i != self.held and not self.fallen[i] and self.height[i] == 0 and self.hand[1] < .36 - 1e-9 and .055 < far[i] < .24:
                self.fallen[i] = 1
        if before >= .3 and self.open < .3 and self.held is None:                                          # the fingers close
            for i in range(3):
                if not self.fallen[i] and far[i] <= .055 and abs(self.hand[1] - self.height[i] - GRASP) < .09:
                    self.held, self.below = i, self.height[i] - self.hand[1]
        if self.held is not None:
            i = self.held
            self.cups[i], self.height[i] = [self.hand[0], self.hand[2]], max(0, self.hand[1] + self.below)
            if self.open >= .5:                                                                            # let it go
                in_bin = abs(self.cups[i][0] - self.bin[0]) < .16 and abs(self.cups[i][1] - self.bin[1]) < .13
                self.held, self.done, self.height[i], self.fallen[i] = None, (i, bool(in_bin)), .05 if in_bin else 0, 0 if in_bin else 1


def person(world, goal, rng):
    """What a person would do, 50 times per second: with shaky hands, not always the same way, and with little breaks.
    A list of (where should the hand be, open or closed)."""
    shake = lambda s: rng.normal(0, s, 3)
    cup = np.array([world.cups[goal][0], 0, world.cups[goal][1]])
    bin_ = np.array([world.bin[0], 0, world.bin[1]])
    up = rng.uniform(.75, 1.0)
    plan = [(cup + [0, up, 0] + shake(.03), 1), (None, 1), (cup + [0, GRASP, 0] + shake(.008), 1), (None, 1), (None, 0), (cup + [0, up, 0] + shake(.03), 0),
            (bin_ + [0, up, 0] + shake(.03), 0), (None, 0), (bin_ + [0, .42, 0] + shake(.02), 0), (None, 1), (bin_ + [0, up, 0] + shake(.03), 1)]
    hand, out, speed = world.hand.copy(), [], rng.uniform(.013, .022)
    for place, grip in plan:
        if place is None:                                      # a break: 4 to 25 steps, and nothing happens
            out += [(hand + shake(.0015), grip) for _ in range(int(rng.integers(4, 26)))]
            continue
        way = np.linalg.norm(place - hand)
        n, a, bow = max(4, int(np.ceil(way / speed * 1.25))), hand.copy(), shake(.04)
        bow[1] = 0
        for j in range(1, n + 1):
            u = j / n
            u = u * u * (3 - 2 * u) * .6 + u * .4              # start slowly and stop slowly
            out.append((a + (place - a) * u + bow * np.sin(np.pi * u) * min(1, way) * (1 if abs(place[1] - a[1]) < .3 else .1) + shake(.0015), grip))
        hand = np.asarray(place, float).copy()
    return out
