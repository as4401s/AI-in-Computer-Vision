"""Measure a real camera with photos of a chessboard.

What it does : finds the 54 inner corners in every photo, searches for the camera that fits best,
               and prints K, the distortion and the reprojection error
What it needs: NumPy and OpenCV (pip install numpy opencv-python)
What to expect: focal length 536 pixels, middle at 342 and 236, less than half a pixel of error
Run          : python code/calibrate_camera.py
               python code/calibrate_camera.py --save straight      (also writes corrected photos)
               python code/calibrate_camera.py --photos my_folder    (your own photos of a 9 x 6 board)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--photos", default=HERE.parent / "data" / "opencv_calibration_samples")
ap.add_argument("--corners", default="9x6", help="inner corners of the board, across x down")
ap.add_argument("--save", help="folder for the corrected photos")
args = ap.parse_args()
across, down = map(int, args.corners.split("x"))

# 1. Where are the corners on the real board? We count in squares: 0,0 then 1,0 then 2,0 and so on.
board = np.zeros((across * down, 3), np.float32)
board[:, :2] = np.mgrid[0:across, 0:down].T.reshape(-1, 2)

# 2. Where are the corners in every photo?
photos, seen = [], []
for path in sorted(Path(args.photos).glob("*.jpg")):
    grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    found, corners = cv2.findChessboardCorners(grey, (across, down))
    if not found:
        print(path.name, "board not found, skipped")
        continue
    # look again at each corner, more exactly than one pixel
    corners = cv2.cornerSubPix(grey, corners, (11, 11), (-1, -1), (3, 30, 0.001))
    photos.append(path)
    seen.append(corners)
print(f"{len(photos)} photos with {len(board)} corners each: {len(photos) * len(board)} corners")

# 3. Search for the camera that fits best. The program moves all numbers a little, again and again,
#    until the calculated corners land on the corners in the photos.
size = grey.shape[::-1]
error, K, bend, turns, moves = cv2.calibrateCamera([board] * len(seen), seen, size, None, None)

print(f"\nfocal length     : {K[0, 0]:.0f} and {K[1, 1]:.0f} pixels")
print(f"principal point  : {K[0, 2]:.0f}, {K[1, 2]:.0f}  (the picture is {size[0]} x {size[1]})")
print(f"radial distortion: {bend.ravel()[0]:.2f}  (the first of five numbers)")
print(f"\nreprojection error: {error:.2f} pixels (the smaller, the better)")

# 4. Turn the effect around: every pixel goes back to where it belongs.
if args.save:
    out = Path(args.save)
    out.mkdir(parents=True, exist_ok=True)
    for path in photos:
        cv2.imwrite(str(out / path.name), cv2.undistort(cv2.imread(str(path)), K, bend))
    print("corrected photos are in", out)
