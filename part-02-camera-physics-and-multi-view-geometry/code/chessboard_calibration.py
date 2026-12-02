"""
chessboard_calibration.py - calibrate a camera from pictures of a chessboard (Zhang's method, in OpenCV).

What it does
    1. Finds the inner corners of a printed chessboard in every picture in a folder.
    2. Gives every corner its 3D position on the board (the board is flat, so z = 0).
    3. Calls cv2.calibrateCamera, which solves for the intrinsic matrix K, the five distortion
       coefficients (k1, k2, p1, p2, k3) and the pose [R|t] of the board in every picture.
    4. Prints K, the distortion, the field of view and the re-projection error (how many pixels
       the model is off on average): the quality number to read. It also prints how straight the
       rows of corners are before and after the lens bending is removed.
    5. Optionally saves an undistorted copy of each picture, so you can see straight lines return.

What it needs
    Python 3.9 or newer, numpy and opencv-python (pip install numpy opencv-python).
    The sample pictures are in ../data/opencv_calibration_samples (from the OpenCV sample data,
    Apache-2.0 licence). Use your own pictures with --images my_folder.

What to expect
    About 30 lines of text; compare with the expected output in the part README.

How to use your own camera
    Print a chessboard, stick it on something flat, take 10 to 20 pictures from different distances
    and angles (tilt it, fill the corners of the picture), then run:
        python chessboard_calibration.py --images my_folder --pattern 9x6 --square-size 25
    --pattern is the number of INNER corners across x down, --square-size is one square in millimetres.
"""

import argparse
import glob
import os

import cv2
import numpy as np


def find_corners(image_paths, pattern):
    """Find the chessboard corners in each picture. Returns the usable pictures, their corners and the picture size."""
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)   # stop refining at 0.001 px or 30 steps
    used, corners_all, size = [], [], None
    for path in image_paths:
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = gray.shape[::-1]                                  # (width, height)
        found, corners = cv2.findChessboardCorners(gray, pattern, None)
        if not found:
            print(f"   {os.path.basename(path)}: board not found, skipped")
            continue
        # Refine each corner to a fraction of a pixel; calibration quality depends on this.
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        used.append(path)
        corners_all.append(corners)
    return used, corners_all, size


def board_points(pattern, square_size):
    """3D corner positions on the flat board: (0,0,0), (1,0,0), ... in units of one square, times the square size."""
    pts = np.zeros((pattern[0] * pattern[1], 3), np.float32)
    pts[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    return pts * square_size


def reprojection_errors(object_points, image_points, rvecs, tvecs, K, dist):
    """For each picture, project the known board corners with the estimated camera and measure the
    average distance (in pixels) to the corners that were really detected."""
    errors = []
    for obj, img, rvec, tvec in zip(object_points, image_points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        diff = img.reshape(-1, 2) - projected.reshape(-1, 2)     # reshape: OpenCV 4 and 5 return different shapes
        errors.append(float(np.sqrt((diff ** 2).sum(axis=1)).mean()))
    return errors


def row_bend(points, pattern):
    """How far the corners of each row of the board are from the best straight line through that row (RMS, pixels)."""
    cols, rows = pattern
    pts = np.asarray(points, dtype=float).reshape(rows, cols, 2)
    off = []
    for row in pts:
        centred = row - row.mean(axis=0)
        _, _, vt = np.linalg.svd(centred, full_matrices=False)     # vt[0] is the direction of the line, vt[1] is across it
        off.extend((centred @ vt[1]).tolist())                     # distance of each corner from the line
    return float(np.sqrt(np.mean(np.square(off))))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Chessboard camera calibration with OpenCV")
    parser.add_argument("--images", default=os.path.join(here, "..", "data", "opencv_calibration_samples"),
                        help="folder with chessboard pictures (jpg or png)")
    parser.add_argument("--pattern", default="9x6", help="inner corners across x down, for example 9x6")
    parser.add_argument("--square-size", type=float, default=1.0, help="size of one square (any unit; the pose uses the same unit)")
    parser.add_argument("--first", type=int, default=None, help="use only the first N pictures (try 3, 5, 8 to see how the numbers settle as pictures are added)")
    parser.add_argument("--save-undistorted", default=None, help="folder to write undistorted copies of the pictures")
    args = parser.parse_args()

    cols, rows = (int(v) for v in args.pattern.lower().split("x"))
    pattern = (cols, rows)
    paths = sorted(glob.glob(os.path.join(args.images, "*.jpg")) + glob.glob(os.path.join(args.images, "*.png")))
    if args.first:
        paths = paths[:args.first]
    print(f"1. Finding the corners ({cols} x {rows} inner corners) in {len(paths)} pictures")
    used, image_points, size = find_corners(paths, pattern)
    print(f"   boards found in {len(used)} of {len(paths)} pictures; picture size {size[0]} x {size[1]} pixels")
    if len(used) < 3:
        raise SystemExit("Need at least 3 usable pictures (10 or more is better).")

    object_points = [board_points(pattern, args.square_size)] * len(used)
    # The heart of it: solve for K, the distortion and one pose per picture, by minimising the re-projection error.
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, size, None, None)

    print("\n2. The intrinsic matrix K (pixels)")
    for row in K:
        print("   [" + "  ".join(f"{v:9.2f}" for v in row) + "]")
    k1, k2, p1, p2, k3 = dist.ravel()[:5]
    print("\n3. The distortion coefficients")
    print(f"   k1 = {k1:.4f}   k2 = {k2:.4f}   p1 = {p1:.4f}   p2 = {p2:.4f}   k3 = {k3:.4f}")

    fov_h = 2 * np.degrees(np.arctan(size[0] / 2 / K[0, 0]))
    print(f"\n4. Horizontal field of view = 2 x atan({size[0] / 2:.0f} / {K[0, 0]:.1f}) = {fov_h:.1f} degrees")

    errors = reprojection_errors(object_points, image_points, rvecs, tvecs, K, dist)
    print("\n5. Re-projection error (pixels): the quality number")
    print(f"   RMS error reported by OpenCV: {rms:.3f} px")
    print(f"   mean error per picture: {np.mean(errors):.3f} px; best {min(errors):.3f}, worst {max(errors):.3f}")
    for path, e, tvec in zip(used, errors, tvecs):
        print(f"   {os.path.basename(path):12s} error {e:.3f} px   board is {float(np.linalg.norm(tvec)):.1f} units from the camera")

    # Straightness check: undistort the corner positions with the estimated model, then see how straight each row of corners is.
    bend_before, bend_after = [], []
    for pts in image_points:
        flat = pts.reshape(-1, 2)
        fixed_pts = cv2.undistortPoints(flat.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)   # same pixels, lens bending removed
        bend_before.append(row_bend(flat, pattern))
        bend_after.append(row_bend(fixed_pts, pattern))
    print("\n6. Straightness of the rows of corners (RMS distance from a straight line, pixels)")
    print(f"   before undistorting: {min(bend_before):.2f} to {max(bend_before):.2f}   after undistorting: {min(bend_after):.2f} to {max(bend_after):.2f}")

    print(f"\n7. Parameters estimated: 4 intrinsic + 5 distortion + 6 per picture x {len(used)} pictures = {9 + 6 * len(used)}")

    if args.save_undistorted:
        os.makedirs(args.save_undistorted, exist_ok=True)
        for path in used:
            gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            fixed = cv2.undistort(gray, K, dist)                 # remap every pixel with the estimated model
            cv2.imwrite(os.path.join(args.save_undistorted, os.path.basename(path)), fixed)
        print(f"\nUndistorted copies written to {args.save_undistorted}")


if __name__ == "__main__":
    main()
