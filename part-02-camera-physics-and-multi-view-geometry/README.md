# AI in Computer Vision 2: Camera Physics and Multi-View Geometry

Code for the second video of the course. It reproduces every number worked by hand in the video, builds a small camera model with NumPy, calibrates a camera from real chessboard pictures with OpenCV, and prints the shape and size of every block of the camera pipeline.

## What the video covers
How a camera turns light into a grid of numbers and how a pixel can be traced back into 3D space. The pinhole picture and why a straight road looks like a triangle, focal length and field of view, extrinsics (where the camera is) and intrinsics (what the camera is like) with homogeneous coordinates, lens distortion, rolling and global shutters, the image signal processor (Bayer demosaicing, white balance, colour matrix, gamma), and chessboard calibration. The camera pipeline (lens, colour-filter sensor, image signal processor) is drawn block by block with the shape of the tensor after each block.

## What is in this folder
| Path | What it holds |
|---|---|
| `code/worked_examples.py` | Every number worked by hand in the video: pinhole picture, road width on screen, world to pixel, field of view and crop factor, distortion, rolling shutter, photons to a number, the processor stages, pixel to 3D. Needs only NumPy. |
| `code/pinhole_distort_unproject.py` | A small camera model with four main functions (project, distort, undistort, unproject onto the road) and two small helpers, with a straight pole that bends under distortion and a round trip from 3D to pixel and back. Needs only NumPy. |
| `code/chessboard_calibration.py` | Chessboard calibration with OpenCV: finds the corners, solves for K and the five distortion coefficients, prints the re-projection error, and can save undistorted pictures. Works with your own pictures. |
| `code/camera_pipeline_shapes.py` | Simulates the camera pipeline on a photo and prints the shape, the count of numbers and the tunable numbers after every block. NumPy and Pillow. |
| `data/opencv_calibration_samples/` | 13 chessboard photos (640 x 480, grey) from the OpenCV sample data, Apache-2.0 licence (see `data/README.md`). One photo has a black box over a face in the background. |
| `data/cat.jpg` | Sample photo (451 x 300 pixels), CC0, by Stefan van der Walt, from the scikit-image sample data. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/pinhole_distort_unproject.py
python code/chessboard_calibration.py
python code/camera_pipeline_shapes.py
```

Use your own camera: print a chessboard, stick it on something flat, take 10 to 20 pictures from different distances and angles (tilt the board, fill the corners of the picture), then run `python code/chessboard_calibration.py --images my_folder --pattern 9x6 --square-size 25`. The pattern is the number of inner corners across x down, and the square size is one square in millimetres. Add `--save-undistorted out_folder` to see straight lines return. Add `--save out_folder` to `camera_pipeline_shapes.py` to look at the colour mosaic and the final picture.

Change one number at a time (the focal length, the camera height, a distortion coefficient) and run again to see what happens.

## Expected output
Versions used for this output: Python 3.12, NumPy 2.5, OpenCV 5.0, Pillow 13. Later versions can differ in the last digit of the calibration output.

### `worked_examples.py`
```
1. The pinhole picture
   a 2 m tall object 10 m away, wall 0.1 m behind the hole: image 2 cm tall (upside down)
   a 2 m tall object 10 m away, wall 0.2 m behind the hole: image 4 cm tall (upside down)
   focal length in pixels = 5 mm / 5 micrometres = 1000 pixels

2. Why a straight road looks like a triangle
   camera 1.5 m above the road, f = 1000 px, lane edges 1.75 m either side
   distance   left edge (u, v)   right edge (u, v)   road width on screen
      10 m   (  785.0,  690.0)   ( 1135.0,  690.0)    350.0 px
      20 m   (  872.5,  615.0)   ( 1047.5,  615.0)    175.0 px
      50 m   (  925.0,  570.0)   (  995.0,  570.0)     70.0 px
     100 m   (  942.5,  555.0)   (  977.5,  555.0)     35.0 px
   as the distance grows both edges close in on the point (960, 540): the horizon.

3. Extrinsics, intrinsics and homogeneous coordinates
   world point [3.0, 0.0, 4.0] m
   camera frame: R x + t = [3.0, 0.5, 5.0] m  (3 m right, 0.5 m down, 5 m ahead)
   pixel: u = 960 + 1000 x 3 / 5 = 1560, v = 540 + 1000 x 0.5 / 5 = 640
   one product K [R|t] X = [7800.0, 3200.0, 5.0]; divide by s = 5 -> (1560, 640)
   numbers in this camera model: 4 intrinsic (fx, fy, cx, cy) + 6 extrinsic (3 rotation + 3 shift) = 10

4. Field of view, focal length and crop factor
   example camera: horizontal field of view = 2 x atan(960 / 1000) = 87.7 degrees
   1,600 px wide picture, 70 degree field of view -> f = 1143 px
   1,600 px wide picture, 110 degree field of view -> f = 560 px
   sensor 9.6 x 5.4 mm, diagonal 11.01 mm; full frame diagonal 43.27 mm
   crop factor = 43.27 / 11.01 = 3.93; equivalent focal length = 5 x 3.93 = 19.6 mm

5. Lens distortion
   ideal pixel (1560, 640) -> normalised (0.6, 0.1); r^2 = 0.37
   k1 = -0.2: factor = 1 - 0.2 x 0.37 = 0.926
   distorted pixel (1516, 633): 45 pixels closer to the centre
   flat-road distance from the ideal row 640: 15.0 m; from the recorded row 632.6: 16.2 m (an error of 1.2 m)
   five numbers describe the lens: k1, k2, p1, p2, k3

6. Rolling shutter
   1000 rows x 10 microseconds = 10 ms from top row to bottom row
   an object moving 2000 px per second moves 20 px in that time: a vertical edge leans 20 px
   a global shutter reads all rows at the same moment: skew = 0 px
   at 20 m with f = 1000 px, 20 px is 20 x 20 / 1000 = 0.4 m across the height of the picture

7. From photons to a number
   1000 photons x quantum efficiency 0.60 = 600 electrons
   600 electrons x gain 0.41 digital numbers per electron = 246

8. The image signal processor
   sensor 4,000 x 3,000 = 12,000,000 measured numbers (one colour each)
   output [3, 3000, 4000] = 36,000,000 numbers; 24,000,000 of them are estimated
   demosaicing: green at a blue pixel = (120 + 124 + 118 + 130) / 4 = 123
   white balance: raw grey card (R, G, B) = [50, 100, 80]; gains = [2.0, 1.0, 1.25]; result = [100, 100, 100]
   colour matrix: rows add to [1.0, 1.0, 1.0]; (120, 100, 60) -> [138, 104, 44]
   gamma: 0.18 ^ (1 / 2.2) = 0.4587 -> 117 of 255 (the exact sRGB curve gives 118)
   tunable numbers in this simplified pipeline: 3 gains + 9 matrix entries + 1 gamma = 13

9. From a pixel back into 3D
   pixel (1160, 640): z = 1000 x 1.5 / (640 - 540) = 15 m; x = (1160 - 960) x 15 / 1000 = 3.0 m
   a road point at 50 m sits on row 570; one row lower reads 48.4 m, one row higher reads 51.7 m
   one pixel is 1 / f = 0.001 radians: 5 cm sideways at 50 m
   two cameras 0.5 m apart, disparity 25 px: z = 1000 x 0.5 / 25 = 20 m
```

### `pinhole_distort_unproject.py`
```
1. A straight pole near the edge of the picture, ideal pixels versus distorted pixels
   y (m, down)   ideal (u, v)        distorted (u, v)    shift
   -1.50         ( 1585.0,  165.0)   ( 1526.3,  200.6)    68.7 px
   -1.00         ( 1585.0,  290.0)   ( 1533.8,  310.8)    55.2 px
   -0.50         ( 1585.0,  415.0)   ( 1538.6,  424.6)    47.4 px
   +0.00         ( 1585.0,  540.0)   ( 1540.4,  540.4)    44.6 px
   +0.50         ( 1585.0,  665.0)   ( 1538.9,  656.2)    46.9 px
   +1.00         ( 1585.0,  790.0)   ( 1534.5,  770.3)    54.2 px
   +1.50         ( 1585.0,  915.0)   ( 1527.2,  881.0)    67.0 px
   largest distance of the distorted points from their best straight line: 7.50 px (ideal: 0.00)

2. Undistort the recorded pixels
   largest difference between undistorted and ideal pixels: 0.000000 px

3. Project a point, then unproject it again
   3D point [3.0, 1.5, 15.0] -> pixel (1160.0, 640.0) -> 3D point [3.0, 1.5, 15.0]
   a pixel alone is a ray; the flat-road assumption (known camera height) picks the point on it.
```

### `chessboard_calibration.py`
```
1. Finding the corners (9 x 6 inner corners) in 13 pictures
   boards found in 13 of 13 pictures; picture size 640 x 480 pixels

2. The intrinsic matrix K (pixels)
   [   536.07       0.00     342.37]
   [     0.00     536.02     235.54]
   [     0.00       0.00       1.00]

3. The distortion coefficients
   k1 = -0.2651   k2 = -0.0463   p1 = 0.0018   p2 = -0.0003   k3 = 0.2510

4. Horizontal field of view = 2 x atan(320 / 536.1) = 61.7 degrees

5. Re-projection error (pixels): the quality number
   RMS error reported by OpenCV: 0.409 px
   mean error per picture: 0.235 px; best 0.141, worst 0.846
   left01.jpg   error 0.170 px   board is 16.8 units from the camera
   left02.jpg   error 0.846 px   board is 14.7 units from the camera
   left03.jpg   error 0.159 px   board is 13.4 units from the camera
   left04.jpg   error 0.177 px   board is 14.1 units from the camera
   left05.jpg   error 0.141 px   board is 13.7 units from the camera
   left06.jpg   error 0.162 px   board is 15.3 units from the camera
   left07.jpg   error 0.188 px   board is 15.9 units from the camera
   left08.jpg   error 0.214 px   board is 13.5 units from the camera
   left09.jpg   error 0.222 px   board is 11.9 units from the camera
   left11.jpg   error 0.153 px   board is 14.4 units from the camera
   left12.jpg   error 0.178 px   board is 13.7 units from the camera
   left13.jpg   error 0.286 px   board is 12.3 units from the camera
   left14.jpg   error 0.153 px   board is 13.4 units from the camera

6. Straightness of the rows of corners (RMS distance from a straight line, pixels)
   before undistorting: 0.47 to 1.20   after undistorting: 0.06 to 0.17

7. Parameters estimated: 4 intrinsic + 5 distortion + 6 per picture x 13 pictures = 87
```
Reading it: K holds the focal length (about 536 pixels in x and y) and the centre of the picture (about 342, 236). The first distortion coefficient k1 is negative, which means barrel distortion. The re-projection error of 0.409 pixels is the quality number: the model puts the corners within a fraction of a pixel of where they were found. The mean per picture (0.235) is smaller than the RMS (0.409) because the RMS squares the errors first, so the one weaker picture (left02, 0.846) counts more. Section 6 is a second test you can see: the corners along each row of the board lie on a straight line in the real world, so after the lens bending is removed they should lie closer to a line than before (here from 0.47 to 1.20 pixels of bend down to 0.06 to 0.17).

Fewer pictures, different numbers: `python code/chessboard_calibration.py --first 3` (also try 5 and 8) shows how the estimate settles as pictures are added. With 13 pictures the centre is at (342.4, 235.5) and k1 is -0.265; with only 3 pictures the centre moves to about (336.9, 241.0) and k1 to about -0.221.

### `camera_pipeline_shapes.py`
```
Scene: cat.jpg, 451 x 300 pixels

Block by block (shape, numbers held, tunable numbers):
   scene light              shape [3, 300, 451]       405,900 numbers   tunable  0  what the lens delivers (before the warm lamp tint)
   lens + lamp tint         shape [3, 300, 451]       405,900 numbers   tunable  0  focal length and distortion act here
   colour-filter sensor     shape [300, 451]          135,300 numbers   tunable  1  one colour per pixel; gain 0.41 DN per electron
      measured: 67,650 green (50%), 33,900 red (25%), 33,750 blue (25%)
   demosaicing              shape [3, 300, 451]       405,900 numbers   tunable  0  270,600 of these numbers are estimated
      mean absolute difference from the true values: 24.9 of 4095 (0.61%)
   white balance            shape [3, 300, 451]       405,900 numbers   tunable  3  gains R 1.02, G 1.00, B 1.94
   colour matrix            shape [3, 300, 451]       405,900 numbers   tunable  9  3 x 3 = 9 numbers
   gamma + 8-bit picture    shape [3, 300, 451]       405,900 numbers   tunable  1  what the file stores

Tunable numbers in the processor: 3 gains + 9 matrix entries + 1 gamma = 13
Mid-tone check: 0.18 of the light -> 117 of 255 after gamma
Numbers measured: 135,300; numbers in the picture: 405,900
```
The sensor measures 135,300 numbers (one colour each) and the picture file holds 405,900: two thirds of the numbers are estimated by demosaicing.

## Notes
- The example camera in the video (1,920 x 1,080 pixels, 5 millimetre lens, 5 micrometre pixels, mounted 1.5 m above the road) is simplified and chosen so the arithmetic is easy to follow. The calibrated camera in `chessboard_calibration.py` is a real camera.
- `worked_examples.py` uses a plain power of 1 over 2.2 for the gamma curve and prints the exact sRGB value (118) next to it.
- The calibration pictures come from the OpenCV sample data. Photos of a printed board are all the method needs; no special equipment is required.
