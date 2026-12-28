"""A Kalman filter for one box: guess where it will be, look, and correct the guess.

What it needs:   numpy
What to expect:  a class that the trackers use. Run it on its own: a car drives to the right, the detector is a little wrong
                 every time and sees nothing for five pictures. The filter still knows where the car is

The state has eight numbers, like in BoT-SORT: the middle of the box (x, y), its width and height, and how fast
each of these four numbers changes per picture.
"""
import numpy as np

STEP = np.eye(8) + np.eye(8, k=4)                  # new place = old place + speed
LOOK = np.eye(4, 8)                                # the detector only sees the first four numbers
PLACE, SPEED = 1 / 20, 1 / 160                     # how much we trust the guess, as a part of the size of the box


class Kalman:
    def __init__(self, box):
        """box = [x, y, width, height]. At the beginning, we don't know the speed: a large uncertainty."""
        self.x = np.r_[box, np.zeros(4)].astype(float)
        self.P = np.diag((np.r_[[2 * PLACE] * 4, [10 * SPEED] * 4] * self.size()) ** 2)

    def size(self):
        """Large boxes move more pixels than small ones, so all uncertainties grow with the box."""
        w, h = self.x[2:4]
        return np.array([w, h] * 4)

    def predict(self):
        """Guess: one picture further. The uncertainty grows."""
        Q = np.diag((np.r_[[PLACE] * 4, [SPEED] * 4] * self.size()) ** 2)
        self.x = STEP @ self.x
        self.P = STEP @ self.P @ STEP.T + Q
        return self.x[:4]

    def spread(self):
        """How far away from the guess can the detector be? A matrix for x, y, width and height."""
        R = np.diag((PLACE * self.size()[:4]) ** 2)
        return LOOK @ self.P @ LOOK.T + R

    def update(self, box):
        """Look: the new place lies between the guess and the box."""
        S = self.spread()
        K = self.P @ LOOK.T @ np.linalg.inv(S)   # the gain: how far do we go?
        self.x = self.x + K @ (np.asarray(box) - LOOK @ self.x)
        self.P = (np.eye(8) - K @ LOOK) @ self.P
        return K

    def distance(self, box):
        """The squared Mahalanobis distance: how surprising is this box? Above 9.49, it is not our car (95 %)."""
        d = np.asarray(box) - LOOK @ self.x
        return d @ np.linalg.inv(self.spread()) @ d


if __name__ == "__main__":
    luck = np.random.default_rng(1)
    truth = lambda i: np.array([200 + 12 * i, 300, 90, 60])
    car = Kalman(truth(0))
    for i in range(1, 26):
        guess = car.predict().copy()
        seen = truth(i) + luck.normal(0, 3, 4)
        if 14 <= i < 19:                                          # hidden behind a truck
            print(f"picture {i:2d}   guess x = {guess[0]:5.0f}   not seen            truth {truth(i)[0]:4.0f}   "
                  f"+- {np.sqrt(car.P[0, 0]):4.1f}")
            continue
        K = car.update(seen)
        print(f"picture {i:2d}   guess x = {guess[0]:5.0f}   seen x = {seen[0]:5.0f}   truth {truth(i)[0]:4.0f}   "
              f"+- {np.sqrt(car.P[0, 0]):4.1f}   speed {car.x[4]:5.1f}   K = {K[0, 0]:.2f}")
    car.predict()
    print(f"the next picture: a box 12 pixels further has the distance {car.distance(truth(26)):.1f}, "
          f"a box 100 pixels further {car.distance(truth(26) + [88, 0, 0, 0]):.1f}")
