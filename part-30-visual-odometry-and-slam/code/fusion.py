"""Two senses together: a camera (slow, sometimes blind) and an IMU (quick, but it drifts). A small simulation.

Try it:          python fusion.py
You need:        numpy
What comes out:  a drone flies to and fro for 20 seconds. We compare the IMU alone, the camera alone, and both together
"""
import numpy as np

IMU, CAMERA = 200, 20                                                     # so many measurements in one second
BLIND = (8., 10.)                                                         # two seconds without a good picture


def fly(seconds=20):
    """The true flight along a line: place, speed and acceleration."""
    t = np.arange(0, seconds, 1 / IMU)
    w1, w2 = 2 * np.pi / 7, 2 * np.pi / 3.1
    place = 2 * (1 - np.cos(w1 * t)) + .4 * np.sin(w2 * t) - .4 * w2 * t * np.exp(-3 * t)
    speed = np.gradient(place, 1 / IMU)
    return t, place, speed, np.gradient(speed, 1 / IMU)


def together(t, acceleration, seen):
    """A Kalman filter: the IMU says how the place changes, and every picture pulls it back."""
    x, P, dt, out = np.zeros(3), np.diag([.01, .01, .04]), 1 / IMU, []    # place, speed, and the constant error of the IMU
    F = np.array([[1, dt, -dt * dt / 2], [0, 1, -dt], [0, 0, 1]])
    for i in range(len(t)):
        x = F @ x + np.array([dt * dt / 2, dt, 0]) * acceleration[i]
        P = F @ P @ F.T + np.diag([1e-8, 4e-6, 1e-9])
        if not np.isnan(seen[i]):
            gain = P[:, 0] / (P[0, 0] + .03 ** 2)
            x, P = x + gain * (seen[i] - x[0]), P - np.outer(gain, P[0])
        out.append(x[0])
    return np.array(out)


if __name__ == "__main__":
    luck = np.random.default_rng(3)
    t, place, speed, a = fly()
    imu = a + .08 + luck.normal(0, .15, len(t))                           # always 0.08 too much, and noise
    seen = np.full(len(t), np.nan)
    seen[::IMU // CAMERA] = place[::IMU // CAMERA] + luck.normal(0, .03, len(t[::IMU // CAMERA]))
    seen[(t > BLIND[0]) & (t < BLIND[1])] = np.nan
    alone = np.cumsum(np.cumsum(imu) / IMU) / IMU
    camera = np.interp(t, t[~np.isnan(seen)], seen[~np.isnan(seen)])
    both = together(t, imu, seen)
    dark = (t > BLIND[0]) & (t < BLIND[1])
    for name, x in (("the IMU alone", alone), ("the camera alone", camera), ("both together", both)):
        e = np.abs(x - place)
        print(f"{name:18s} on average {100 * e.mean():7.1f} cm wrong; at the end {100 * e[-1]:7.1f} cm; in the dark up to {100 * e[dark].max():6.1f} cm")
    from slam import DATA
    np.savez(DATA / "results/fusion.npz", t=t, place=place, alone=alone, camera=camera, both=both, seen=seen)
