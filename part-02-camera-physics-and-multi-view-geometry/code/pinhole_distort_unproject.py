"""
pinhole_distort_unproject.py - project, distort, undistort and unproject with NumPy only.

What it does
    Builds a tiny camera model from four main functions (plus two small helpers, to_normalised()
    and to_pixels(), that convert between pixels and normalised coordinates) and uses it on a straight road:
      project()          3D point in the camera frame -> pixel (the pinhole model, K and [R|t]),
      distort()          the Brown-Conrady lens model with five coefficients (k1, k2, p1, p2, k3),
      undistort()        the inverse of distort(), found by repeating a small correction,
      unproject_ground() pixel + camera height -> 3D point on a flat road.
    Then it shows three things from Video 2: a straight lane edge bends under distortion,
    undistort() brings it back, and projecting a point and unprojecting it again returns
    the same 3D point.

What it needs
    Python 3.9 or newer and NumPy (pip install numpy). No pictures, no internet.

What to expect
    A few lines of text. Compare with the expected output in the part README.

How to play with it
    Change K, the distortion coefficients or the camera height and run it again.
"""

import numpy as np

# Example camera: 1920 x 1080 picture, focal length 1000 px, centre (960, 540), mounted 1.5 m above the road.
K = np.array([[1000.0, 0.0, 960.0],
              [0.0, 1000.0, 540.0],
              [0.0, 0.0, 1.0]])
CAMERA_HEIGHT_M = 1.5
# Lens coefficients in the order OpenCV uses: k1, k2, p1, p2, k3 (mild barrel distortion).
DIST = np.array([-0.20, 0.05, 0.001, -0.0005, 0.0])


def project(points_world, R=np.eye(3), t=np.zeros(3), K=K):
    """Pinhole projection of N x 3 world points: X_cam = R X + t, then pixel = K X_cam / depth.
    Returns N x 2 pixel coordinates."""
    cam = np.asarray(points_world, dtype=float) @ R.T + t       # world -> camera frame (extrinsics)
    uvw = cam @ K.T                                            # camera frame -> (s u, s v, s) (intrinsics)
    return uvw[:, :2] / uvw[:, 2:3]                             # divide by s, the depth


def distort(xn, yn, dist=DIST):
    """Brown-Conrady distortion of normalised coordinates (x, y) = ((u - cx) / f, (v - cy) / f).
    Radial part: scale by 1 + k1 r^2 + k2 r^4 + k3 r^6. Tangential part: p1 and p2 shift the point
    when the lens is not parallel to the sensor."""
    k1, k2, p1, p2, k3 = dist
    r2 = xn * xn + yn * yn
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn * xn)
    yd = yn * radial + p1 * (r2 + 2 * yn * yn) + 2 * p2 * xn * yn
    return xd, yd


def undistort(xd, yd, dist=DIST, iterations=20):
    """Invert distort() by fixed-point iteration: guess, distort the guess, correct by the difference."""
    x, y = xd.copy(), yd.copy()                                 # start from the distorted point itself
    for _ in range(iterations):
        gx, gy = distort(x, y, dist)
        x, y = x - (gx - xd), y - (gy - yd)
    return x, y


def to_normalised(uv, K=K):
    """Pixels -> normalised coordinates (remove the centre, divide by the focal length)."""
    return (uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1]


def to_pixels(xn, yn, K=K):
    """Normalised coordinates -> pixels."""
    return np.stack([K[0, 0] * xn + K[0, 2], K[1, 1] * yn + K[1, 2]], axis=1)


def unproject_ground(uv, K=K, camera_height=CAMERA_HEIGHT_M):
    """A pixel is a ray. On a flat road the ray meets the ground at depth z = f h / (v - cy).
    Returns N x 3 points (x right, y down, z forward) in metres."""
    xn, yn = to_normalised(np.atleast_2d(uv), K)
    z = camera_height / yn                                      # y = z * yn must equal the camera height
    return np.stack([xn * z, yn * z, z], axis=1)


def main():
    # A straight pole 2.5 m to the right of the camera and 4 m ahead, from 1.5 m above the camera (y = -1.5) down to road level (y = +1.5).
    y = np.linspace(-1.5, 1.5, 7)
    pole = np.stack([np.full_like(y, 2.5), y, np.full_like(y, 4.0)], axis=1)
    ideal = project(pole)                                       # what a perfect pinhole sees: a straight vertical line
    xn, yn = to_normalised(ideal)
    xd, yd = distort(xn, yn)
    bent = to_pixels(xd, yd)                                    # what the real lens records
    print("1. A straight pole near the edge of the picture, ideal pixels versus distorted pixels")
    print("   y (m, down)   ideal (u, v)        distorted (u, v)    shift")
    for yi, a, b in zip(y, ideal, bent):
        print(f"   {yi:+5.2f}         ({a[0]:7.1f}, {a[1]:6.1f})   ({b[0]:7.1f}, {b[1]:6.1f})   {np.hypot(*(a - b)):5.1f} px")
    # A straight line stays straight if the points keep the same slope; measure how far the bent points stray.
    coeffs = np.polyfit(bent[:, 1], bent[:, 0], 1)              # best straight line u = a v + b through the bent points
    stray = np.abs(np.polyval(coeffs, bent[:, 1]) - bent[:, 0]).max()
    print(f"   largest distance of the distorted points from their best straight line: {stray:.2f} px (ideal: 0.00)")
    print()

    print("2. Undistort the recorded pixels")
    xu, yu = undistort(*to_normalised(bent))
    back = to_pixels(xu, yu)
    print(f"   largest difference between undistorted and ideal pixels: {np.abs(back - ideal).max():.6f} px")
    print()

    print("3. Project a point, then unproject it again")
    ground_point = np.array([[3.0, CAMERA_HEIGHT_M, 15.0]])     # 3 m right, on the road, 15 m ahead
    pixel = project(ground_point)
    again = unproject_ground(pixel)
    print(f"   3D point {ground_point[0].tolist()} -> pixel ({pixel[0, 0]:.1f}, {pixel[0, 1]:.1f}) -> 3D point {np.round(again[0], 3).tolist()}")
    print("   a pixel alone is a ray; the flat-road assumption (known camera height) picks the point on it.")


if __name__ == "__main__":
    main()
