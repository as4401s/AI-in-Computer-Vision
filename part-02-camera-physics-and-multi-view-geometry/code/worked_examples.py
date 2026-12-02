"""
worked_examples.py - every number we worked by hand in Video 2, computed by code.

What it does
    Reproduces the small calculations from "AI in Computer Vision 2: Camera Physics and
    Multi-View Geometry":
      1. the pinhole picture: image size from similar triangles, and focal length in pixels,
      2. why a straight road looks like a triangle (perspective projection of lane edges),
      3. extrinsics and intrinsics: world point -> camera point -> pixel, with homogeneous coordinates,
      4. field of view, focal length and crop factor,
      5. lens distortion (the barrel model with one coefficient),
      6. rolling shutter skew,
      7. from photons to a number (quantum efficiency and gain),
      8. the image signal processor: demosaicing, white balance, colour matrix, gamma,
      9. tracing a pixel back into 3D (ground plane) and two cameras giving depth.

What it needs
    Python 3.9 or newer and NumPy (pip install numpy). Nothing else, no pictures, no internet.

What to expect
    Plain text printed to the terminal. The expected output is listed in the part README,
    so you can compare line by line.

How to play with it
    Change one number at a time (the focal length, the camera height, a distortion
    coefficient) and run it again to see what happens.
"""

import numpy as np

# ---------------------------------------------------------------------------
# The example camera used all through the video (labelled "example camera")
# ---------------------------------------------------------------------------
IMAGE_W, IMAGE_H = 1920, 1080          # picture size in pixels
PIXEL_PITCH_MM = 0.005                 # one pixel is 5 micrometres wide
FOCAL_MM = 5.0                         # distance from the "hole" to the sensor
FOCAL_PX = FOCAL_MM / PIXEL_PITCH_MM   # focal length measured in pixels: 1000
CX, CY = IMAGE_W / 2, IMAGE_H / 2      # principal point: the picture centre (960, 540)
CAMERA_HEIGHT_M = 1.5                  # camera mounted 1.5 m above the road


def intrinsic_matrix(f=FOCAL_PX, cx=CX, cy=CY):
    """Return the 3 x 3 intrinsic matrix K (focal length and centre, all in pixels)."""
    return np.array([[f, 0.0, cx],
                     [0.0, f, cy],
                     [0.0, 0.0, 1.0]])


def project(points_cam, f=FOCAL_PX, cx=CX, cy=CY):
    """Pinhole projection. points_cam is N x 3 in the camera frame: x right, y down, z forward (metres).
    Returns N x 2 pixel coordinates (u, v): u = cx + f x / z and v = cy + f y / z."""
    p = np.asarray(points_cam, dtype=float)
    return np.stack([cx + f * p[:, 0] / p[:, 2], cy + f * p[:, 1] / p[:, 2]], axis=1)


def section_pinhole():
    """Similar triangles in the dark room, then focal length in pixels."""
    print("1. The pinhole picture")
    object_height_m, distance_m = 2.0, 10.0
    for wall in (0.1, 0.2):
        # The image on the wall is upside down; its size follows similar triangles:
        # image height = object height x (hole-to-wall distance) / (object distance).
        image_h = object_height_m * wall / distance_m
        print(f"   a {object_height_m:.0f} m tall object {distance_m:.0f} m away, wall {wall:.1f} m behind the hole: "
              f"image {image_h * 100:.0f} cm tall (upside down)")
    print(f"   focal length in pixels = {FOCAL_MM:.0f} mm / {PIXEL_PITCH_MM * 1000:.0f} micrometres "
          f"= {FOCAL_PX:.0f} pixels")
    print()


def section_road():
    """Why a straight road looks like a triangle."""
    print("2. Why a straight road looks like a triangle")
    print(f"   camera {CAMERA_HEIGHT_M} m above the road, f = {FOCAL_PX:.0f} px, lane edges 1.75 m either side")
    print("   distance   left edge (u, v)   right edge (u, v)   road width on screen")
    for z in (10, 20, 50, 100):
        # Road points are 1.75 m left or right of the camera and 1.5 m below it (y points down).
        pts = np.array([[-1.75, CAMERA_HEIGHT_M, z], [1.75, CAMERA_HEIGHT_M, z]])
        (ul, vl), (ur, vr) = project(pts)
        print(f"   {z:>5} m   ({ul:7.1f}, {vl:6.1f})   ({ur:7.1f}, {vr:6.1f})   {ur - ul:6.1f} px")
    print("   as the distance grows both edges close in on the point (960, 540): the horizon.")
    print()


def section_extrinsics_homogeneous():
    """World point -> camera frame -> pixel, step by step and in one matrix product."""
    print("3. Extrinsics, intrinsics and homogeneous coordinates")
    # Extrinsics: a rotation R (a quarter turn about the vertical axis) and a shift t.
    R = np.array([[0.0, 0.0, 1.0],
                  [0.0, 1.0, 0.0],
                  [-1.0, 0.0, 0.0]])
    t = np.array([-1.0, 0.5, 8.0])
    world_point = np.array([3.0, 0.0, 4.0])
    cam_point = R @ world_point + t                       # X_cam = R X_world + t
    print(f"   world point {world_point.tolist()} m")
    print(f"   camera frame: R x + t = {cam_point.tolist()} m  (3 m right, 0.5 m down, 5 m ahead)")
    u, v = project(cam_point[None, :])[0]
    print(f"   pixel: u = 960 + 1000 x 3 / 5 = {u:.0f}, v = 540 + 1000 x 0.5 / 5 = {v:.0f}")
    # The same thing as one product with homogeneous coordinates: s [u v 1]^T = K [R|t] [X Y Z 1]^T
    K = intrinsic_matrix()
    Rt = np.hstack([R, t[:, None]])                       # 3 x 4
    homogeneous = np.append(world_point, 1.0)             # 4 numbers, the last one is 1
    s_uv = K @ Rt @ homogeneous                           # (s u, s v, s)
    print(f"   one product K [R|t] X = {s_uv.tolist()}; divide by s = {s_uv[2]:.0f} -> ({s_uv[0] / s_uv[2]:.0f}, {s_uv[1] / s_uv[2]:.0f})")
    print("   numbers in this camera model: 4 intrinsic (fx, fy, cx, cy) + 6 extrinsic (3 rotation + 3 shift) = 10")
    print()


def section_field_of_view():
    """Field of view, focal length and crop factor."""
    print("4. Field of view, focal length and crop factor")
    half_w = IMAGE_W / 2
    fov_h = 2 * np.degrees(np.arctan(half_w / FOCAL_PX))
    print(f"   example camera: horizontal field of view = 2 x atan(960 / 1000) = {fov_h:.1f} degrees")
    for fov in (70.0, 110.0):
        f_px = 800.0 / np.tan(np.radians(fov / 2))        # a 1,600-pixel-wide picture has half width 800
        print(f"   1,600 px wide picture, {fov:.0f} degree field of view -> f = {f_px:.0f} px")
    sensor_w, sensor_h = IMAGE_W * PIXEL_PITCH_MM, IMAGE_H * PIXEL_PITCH_MM
    diagonal = float(np.hypot(sensor_w, sensor_h))
    full_frame_diagonal = float(np.hypot(36.0, 24.0))
    crop = full_frame_diagonal / diagonal
    print(f"   sensor {sensor_w:.1f} x {sensor_h:.1f} mm, diagonal {diagonal:.2f} mm; full frame diagonal {full_frame_diagonal:.2f} mm")
    print(f"   crop factor = {full_frame_diagonal:.2f} / {diagonal:.2f} = {crop:.2f}; "
          f"equivalent focal length = {FOCAL_MM:.0f} x {crop:.2f} = {FOCAL_MM * crop:.1f} mm")
    print()


def distort_radial(x, y, k1, k2=0.0, k3=0.0):
    """Radial (Brown-Conrady) distortion of normalised coordinates: scale by 1 + k1 r^2 + k2 r^4 + k3 r^6."""
    r2 = x * x + y * y
    factor = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    return x * factor, y * factor, factor, r2


def section_distortion():
    """Barrel distortion with one coefficient."""
    print("5. Lens distortion")
    u, v = 1560.0, 640.0
    xn, yn = (u - CX) / FOCAL_PX, (v - CY) / FOCAL_PX     # normalised: remove the centre, divide by f
    xd, yd, factor, r2 = distort_radial(xn, yn, k1=-0.2)
    ud, vd = CX + FOCAL_PX * xd, CY + FOCAL_PX * yd
    moved = float(np.hypot(u - ud, v - vd))
    print(f"   ideal pixel ({u:.0f}, {v:.0f}) -> normalised ({xn:.1f}, {yn:.1f}); r^2 = {r2:.2f}")
    print(f"   k1 = -0.2: factor = 1 - 0.2 x {r2:.2f} = {factor:.3f}")
    print(f"   distorted pixel ({ud:.0f}, {vd:.0f}): {moved:.0f} pixels closer to the centre")
    # What happens if a program ignores the distortion and applies the flat-road rule to the recorded row?
    z_true = FOCAL_PX * CAMERA_HEIGHT_M / (v - CY)
    z_naive = FOCAL_PX * CAMERA_HEIGHT_M / (vd - CY)
    print(f"   flat-road distance from the ideal row {v:.0f}: {z_true:.1f} m; from the recorded row {vd:.1f}: {z_naive:.1f} m "
          f"(an error of {z_naive - z_true:.1f} m)")
    print("   five numbers describe the lens: k1, k2, p1, p2, k3")
    print()


def section_rolling_shutter():
    """Skew from reading the rows one after another."""
    print("6. Rolling shutter")
    rows, line_time_s, speed_px_s = 1000, 10e-6, 2000.0
    readout_s = rows * line_time_s                         # time from the first row to the last row
    skew_px = speed_px_s * readout_s                       # how far the object moves meanwhile
    print(f"   {rows} rows x {line_time_s * 1e6:.0f} microseconds = {readout_s * 1000:.0f} ms from top row to bottom row")
    print(f"   an object moving {speed_px_s:.0f} px per second moves {skew_px:.0f} px in that time: a vertical edge leans {skew_px:.0f} px")
    print("   a global shutter reads all rows at the same moment: skew = 0 px")
    lean_m = skew_px * 20.0 / FOCAL_PX                     # a pixel at distance z spans z / f metres
    print(f"   at 20 m with f = {FOCAL_PX:.0f} px, {skew_px:.0f} px is {skew_px:.0f} x 20 / {FOCAL_PX:.0f} = {lean_m:.1f} m across the height of the picture")
    print()


def section_photons_to_number():
    """Quantum efficiency and gain."""
    print("7. From photons to a number")
    photons, quantum_efficiency, gain = 1000, 0.60, 0.41
    electrons = photons * quantum_efficiency               # the fraction that becomes electrons
    digital_number = electrons * gain                      # electrons -> digital number
    print(f"   {photons} photons x quantum efficiency {quantum_efficiency:.2f} = {electrons:.0f} electrons")
    print(f"   {electrons:.0f} electrons x gain {gain:.2f} digital numbers per electron = {digital_number:.0f}")
    print()


def srgb_exact(linear):
    """The exact piecewise sRGB curve (IEC 61966-2-1) for a linear value between 0 and 1."""
    return 12.92 * linear if linear <= 0.0031308 else 1.055 * linear ** (1 / 2.4) - 0.055


def section_isp():
    """The image signal processor, step by step."""
    print("8. The image signal processor")
    megapixels = 4000 * 3000
    print(f"   sensor 4,000 x 3,000 = {megapixels:,} measured numbers (one colour each)")
    print(f"   output [3, 3000, 4000] = {3 * megapixels:,} numbers; {2 * megapixels:,} of them are estimated")
    # Demosaicing: a blue pixel needs a green value; average the four green neighbours.
    greens = [120, 124, 118, 130]
    print(f"   demosaicing: green at a blue pixel = ({' + '.join(map(str, greens))}) / 4 = {sum(greens) / 4:.0f}")
    # White balance: one gain per channel makes a grey card grey.
    raw = np.array([50.0, 100.0, 80.0])
    gains = raw[1] / raw
    print(f"   white balance: raw grey card (R, G, B) = {raw.astype(int).tolist()}; gains = {gains.tolist()}; "
          f"result = {(raw * gains).astype(int).tolist()}")
    # Colour matrix: nine numbers; every row adds to 1 so grey stays grey.
    ccm = np.array([[1.5, -0.3, -0.2],
                    [-0.2, 1.4, -0.2],
                    [0.0, -0.4, 1.4]])
    pixel = np.array([120.0, 100.0, 60.0])
    print(f"   colour matrix: rows add to {np.round(ccm.sum(axis=1), 3).tolist()}; (120, 100, 60) -> {np.round(ccm @ pixel).astype(int).tolist()}")
    # Gamma: a mid-tone of 0.18 (18 percent of the full light) becomes about 117 out of 255.
    linear = 0.18
    print(f"   gamma: 0.18 ^ (1 / 2.2) = {linear ** (1 / 2.2):.4f} -> {linear ** (1 / 2.2) * 255:.0f} of 255 "
          f"(the exact sRGB curve gives {srgb_exact(linear) * 255:.0f})")
    print("   tunable numbers in this simplified pipeline: 3 gains + 9 matrix entries + 1 gamma = 13")
    print()


def section_unproject():
    """Trace a pixel back into 3D with the ground plane, and two cameras for depth."""
    print("9. From a pixel back into 3D")
    u, v = 1160.0, 640.0
    # A pixel is a ray. On a flat road the ray meets the ground where y = camera height:
    # y = z (v - cy) / f, so z = f h / (v - cy), and then x = (u - cx) z / f.
    z = FOCAL_PX * CAMERA_HEIGHT_M / (v - CY)
    x = (u - CX) * z / FOCAL_PX
    print(f"   pixel ({u:.0f}, {v:.0f}): z = 1000 x 1.5 / (640 - 540) = {z:.0f} m; x = (1160 - 960) x {z:.0f} / 1000 = {x:.1f} m")
    # Sensitivity: one pixel of error at 50 m.
    row_at_50 = CY + FOCAL_PX * CAMERA_HEIGHT_M / 50.0
    z_low = FOCAL_PX * CAMERA_HEIGHT_M / (row_at_50 + 1 - CY)
    z_high = FOCAL_PX * CAMERA_HEIGHT_M / (row_at_50 - 1 - CY)
    print(f"   a road point at 50 m sits on row {row_at_50:.0f}; one row lower reads {z_low:.1f} m, one row higher reads {z_high:.1f} m")
    print(f"   one pixel is 1 / f = {1 / FOCAL_PX:.3f} radians: {50 / FOCAL_PX * 100:.0f} cm sideways at 50 m")
    # Two cameras: depth from disparity, z = f B / d.
    baseline_m, disparity_px = 0.5, 25.0
    print(f"   two cameras {baseline_m} m apart, disparity {disparity_px:.0f} px: z = 1000 x 0.5 / 25 = {FOCAL_PX * baseline_m / disparity_px:.0f} m")
    print()


if __name__ == "__main__":
    section_pinhole()
    section_road()
    section_extrinsics_homogeneous()
    section_field_of_view()
    section_distortion()
    section_rolling_shutter()
    section_photons_to_number()
    section_isp()
    section_unproject()
