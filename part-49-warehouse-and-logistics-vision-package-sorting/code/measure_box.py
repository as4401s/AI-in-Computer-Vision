"""Measures a box with one depth camera that hangs two metres above the belt.

The depth picture (480 x 640 numbers) says for every pixel how many millimetres the camera is away from what it sees.
Our picture is simulated, with the noise and the holes of a real camera.

How to run it:   python measure_box.py
What you should see: the size of one box (the true size is 400 x 280 x 220 mm), and then a test with 300 boxes:
                     once with the distance of the box, and once with the distance of the belt, which is wrong.
"""
import cv2
import numpy as np

BELT, FOCAL = 2000.0, 600.0                           # the distance of the belt in mm, the focal length in pixels


def make_depth(rng, size=None, turn=None, place=None):
    """A depth picture of a box on the belt. Gives back the picture and the true size (length, width, height in mm)."""
    size = np.array([rng.uniform(150, 500), rng.uniform(100, 350), rng.uniform(50, 350)]) if size is None else np.array(size, float)
    size[:2] = np.sort(size[:2])[::-1]
    turn = rng.uniform(0, np.pi) if turn is None else turn
    place = rng.uniform(-120, 120, 2) if place is None else np.array(place, float)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    corners = (np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * size[:2] / 2) @ rotation.T + place
    picture = np.full((480, 640), BELT, np.float32)

    def pixels(points, height):
        """Where points at this height are in the picture."""
        return (points / (BELT - height) * FOCAL + [320, 240]).astype(np.float32)

    for i in range(4):                                 # the four sides, one thin line after the other
        for height in size[2] * np.linspace(0, 1, 120):
            p, q = pixels(corners[[i, (i + 1) % 4]], height)
            cv2.line(picture, tuple(np.round(p).astype(int).tolist()), tuple(np.round(q).astype(int).tolist()), float(BELT - height), 1)
    cv2.fillPoly(picture, [np.round(pixels(corners, size[2]) * 16).astype(np.int32)], float(BELT - size[2]), shift=4)
    picture += rng.normal(0, 2, picture.shape)         # noise
    down, right = np.gradient(cv2.GaussianBlur(picture, (3, 3), 0))
    picture[(np.hypot(right, down) > 40) & (rng.random(picture.shape) < .5)] = 0      # holes at the edges
    picture[rng.random(picture.shape) < .01] = 0                                       # and a few everywhere
    return np.round(picture).astype(np.float32), size


def measure(depth, use_belt=False):
    """Length, width and height in millimetres. use_belt=True makes the mistake of the video: it takes the distance of the belt."""
    depth = np.where(depth > 0, depth, BELT)           # a hole tells us nothing, so it counts as belt
    height = cv2.medianBlur((BELT - depth).astype(np.float32), 5)           # mm above the belt
    top = np.percentile(height[height > 20], 95)       # without the noise
    v, u = np.nonzero(abs(height - top) < 12)
    distance = BELT if use_belt else BELT - top
    x = (u - 320) * distance / FOCAL                   # pixels to mm
    y = (v - 240) * distance / FOCAL
    _, (a, b), _ = cv2.minAreaRect(np.float32(np.c_[x, y]))
    one_pixel = distance / FOCAL                       # from the middle of the first pixel to the middle of the last one: one is missing
    return np.array([max(a, b) + one_pixel, min(a, b) + one_pixel, top])


if __name__ == "__main__":
    picture, true_size = make_depth(np.random.default_rng(7), (400, 280, 220), .45, (30, -20))
    print("true size:", true_size, "mm   measured:", measure(picture).round(1), "mm")
    right, wrong = [], []
    for i in range(300):
        picture, true_size = make_depth(np.random.default_rng(i))
        right.append(abs(measure(picture) - true_size))
        wrong.append(abs(measure(picture, use_belt=True) - true_size))
    print("300 boxes, mean error of length, width, height:")
    print("   with the distance of the box: ", np.mean(right, 0).round(1), "mm")
    print("   with the distance of the belt:", np.mean(wrong, 0).round(1), "mm")
