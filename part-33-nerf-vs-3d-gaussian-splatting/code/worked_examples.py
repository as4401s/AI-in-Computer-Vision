"""worked_examples.py : all numbers of the video that you can repeat by hand.

What it needs:   only numpy
What to expect:  one second. It prints the soft hill, the covariance, the projection of one blob, two blended
                 blobs, and how many questions a NeRF asks for one picture.
"""
import numpy as np


def turn_matrix(quaternion):
    """Four numbers (w, x, y, z) become a 3 x 3 table that turns things."""
    w, x, y, z = quaternion / np.linalg.norm(quaternion)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def project(middle, sizes, turn, W, t, focal):
    """One 3D Gaussian becomes a flat spot: middle, 2 x 2 table, distance."""
    x, y, z = W @ middle + t
    cov = turn @ np.diag(sizes ** 2) @ turn.T
    J = focal / z * np.array([[1, 0, -x / z],
                              [0, 1, -y / z]])
    flat = J @ W @ cov @ W.T @ J.T
    return focal / z * np.array([x, y]), flat, z


def blend(blobs, pixel, behind):
    """The colour of one pixel. The blobs are sorted, the nearest one first."""
    colour, light = np.zeros(3), 1.0
    for middle, flat, opacity, paint in blobs:
        away = pixel - middle
        alpha = opacity * np.exp(-0.5 * away @ np.linalg.inv(flat) @ away)
        colour += light * alpha * paint
        light *= 1 - alpha
    return colour + light * behind


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    print("1. the soft hill")
    for steps in range(4):
        print("   %d sizes away from the middle: %3.0f %%" % (steps, 100 * np.exp(-0.5 * steps ** 2)))

    print("2. the covariance of a flat spot, 2 wide and 1 high")
    for degrees in (0, 45):
        c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
        R = np.array([[c, -s], [s, c]])
        print("   turned by %2d degrees:" % degrees, (R @ np.diag([2, 1]) ** 2 @ R.T).round(2).tolist())

    print("3. one blob of 10 centimetres, seen by a camera with a focal length of 800 pixels")
    ball, no_turn, camera, here = np.full(3, .1), np.eye(3), np.eye(3), np.zeros(3)
    for z in (4., 8.):
        spot, flat, _ = project(np.array([0, 0, z]), ball, no_turn, camera, here, 800)
        print("   %d metres away: middle %s, size %.0f pixels" % (z, spot, np.sqrt(flat[0, 0])))
    long, turn = np.array([.3, .1, .05]), turn_matrix(np.array([np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)]))
    spot, flat, z = project(np.array([1., .5, 4.]), long, turn, camera, here, 800)
    print("   a long blob, turned by 45 degrees: middle %s, table %s" % (spot, flat.round(0).tolist()))

    print("4. two blobs in front of a white wall")
    red, blue, white = np.array([1., 0, 0]), np.array([0., 0, 1]), np.ones(3)
    round_spot, middle = np.eye(2) * 400, np.zeros(2)
    print("   red (60 %%) in front of blue (50 %%): %s" % blend([(middle, round_spot, .6, red), (middle, round_spot, .5, blue)], middle, white))
    print("   blue (50 %%) in front of red (60 %%): %s" % blend([(middle, round_spot, .5, blue), (middle, round_spot, .6, red)], middle, white))
    light = 1.0
    for number in (1, 2, 3):
        print("   think: blob %d of 3 gives %.1f %%" % (number, 100 * light * .5))
        light *= .5

    print("5. the numbers of one blob: 3 + 3 + 4 + 1 + 48 = %d" % (3 + 3 + 4 + 1 + 3 * 4 ** 2))
    print("   3 million blobs with 4 bytes per number: %.0f megabytes" % (3e6 * 59 * 4 / 1e6))
    print("6. a NeRF asks 64 + 192 = 256 times per pixel: 800 x 800 x 256 = %.0f million questions" % (800 * 800 * 256 / 1e6))
