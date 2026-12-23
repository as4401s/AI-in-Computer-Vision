"""From the world to a pixel, and all the way back.

What it does : projects a traffic cone into a picture, bends the point like a lens, removes the bend,
               and brings the pixel back into 3D. It also repeats every small calculation of the video.
What it needs: NumPy
What to expect: the printed numbers are the numbers on the screen in Video 2
Run          : python code/project_points.py
"""
import numpy as np


def title(text):
    """Print a heading, so the output is easy to follow."""
    print(f"\n{text}\n" + "-" * len(text))


# The camera of the video: focal length 1000 pixels, picture 1920 x 1080 pixels.
K = np.array([[1000, 0, 960],        # focal length for the width, 0, middle of the picture (from the left)
              [0, 1000, 540],        # 0, focal length for the height, middle of the picture (from the top)
              [0, 0, 1]], float)


def project(point, K):
    """World (seen from the camera: right, down, ahead) to pixel: multiply by K, then divide by the distance."""
    a, b, distance = K @ point       # three numbers; the last one is the distance
    return np.array([a / distance, b / distance])


def unproject(pixel, distance, K):
    """Pixel plus distance back to a point: the same steps in the other direction."""
    ray = np.linalg.inv(K) @ np.array([pixel[0], pixel[1], 1.0])   # the ray of this pixel, for a distance of 1
    return ray * distance


def bend(pixel, K, k1):
    """Radial distortion with one number k1: points near the edge move more than points near the middle."""
    x, y = (pixel[0] - K[0, 2]) / K[0, 0], (pixel[1] - K[1, 2]) / K[1, 1]   # distance from the middle, in focal lengths
    factor = 1 + k1 * (x * x + y * y)
    return np.array([x * factor * K[0, 0] + K[0, 2], y * factor * K[1, 1] + K[1, 2]])


def straighten(pixel, K, k1, steps=20):
    """Undo the bend: guess the straight point, look how far off it lands, correct the guess, repeat."""
    guess = np.array(pixel, float)
    for _ in range(steps):
        guess += np.array(pixel) - bend(guess, K, k1)
    return guess


title("1. Far away means small")
for distance in (10, 20):
    print(f"a person of 2 m at {distance} m: {2 / distance} x 1000 = {2 / distance * 1000:.0f} pixels")

title("2. Wide view and close view")
for focal in (1000, 4000):
    print(f"focal length {focal} pixels, picture 1920 pixels wide: {2 * np.degrees(np.arctan(960 / focal)):.0f} degrees")
print(f"crop factor 36 / 24 = {36 / 24}, so 50 mm looks like {50 * 36 / 24:.0f} mm")

title("3. A point becomes a pixel")
cone = np.array([2.0, 1.0, 10.0])    # 2 m to the right, 1 m below the camera, 10 m ahead
print("K times the point:", (K @ cone).tolist())
pixel = project(cone, K)
print("the cone lands on pixel", pixel.tolist())
half = np.diag([0.5, 0.5, 1]) @ K    # the picture at half its size: focal length and middle are half as large too
print("K for the picture at half size:", half.tolist())
print("in the small picture the cone lands on", project(cone, half).tolist())

title("4. First move, then turn")
parcel, camera = np.array([5, 3]), np.array([1, 2])         # metres to the east, metres to the north
east, north = parcel - camera
print(f"after the move: {east} m east, {north} m north of the camera")
print(f"the camera looks east: {east} m ahead, {north} m to the left")

title("5. The lens bends the picture")
k1 = -0.27                           # the number of the camera with the chessboard photos
print(f"half a focal length from the middle: 0.5 x 0.5 x {k1} = {0.25 * k1:.2f}, about 7 % towards the middle")
bent = bend(pixel, K, k1)
print("the cone with this lens lands on", bent.round(1).tolist())
print("after we remove the bend       ", straighten(bent, K, k1).round(1).tolist())

title("6. And back into the world")
print("pixel", pixel.tolist(), "at 10 m is the point", unproject(pixel, 10, K).round(3).tolist())
print(f"two cameras 0.5 m apart, the object jumps 25 pixels: {1000 * 0.5 / 25:.0f} m away")
print(f"two cameras 0.5 m apart, the object jumps 50 pixels: {1000 * 0.5 / 50:.0f} m away")

title("7. The road and the triangle")
for distance in (10, 20, 50, 100):
    print(f"a lane of 3.5 m, {distance:3d} m ahead: {3.5 / distance * 1000:4.0f} pixels wide")
print(f"camera 1.5 m high, 100 rows below the horizon: {1.5 * 1000 / 100:.0f} m away")

title("8. Small numbers with a large effect")
turn = np.tan(np.radians(1))
print(f"the camera turns by 1 degree: the picture moves {1000 * turn:.0f} pixels, at 50 m that is {50 * turn:.2f} m")
print(f"rolling shutter: 1000 rows x 20 millionths of a second = {1000 * 20e-6} s, a car at 72 km/h drives {72 / 3.6 * 1000 * 20e-6:.1f} m")
