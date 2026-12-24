# AI in Computer Vision 2: Camera Physics and Multi-View Geometry

Code for the second video of the course. It follows a point from the world to a pixel and back, measures a real camera with a chessboard, and turns the raw numbers of a real sensor into a photo.

## What the video covers
The pinhole camera and the focal length, the matrix K (intrinsics), where the camera stands and which way it looks (extrinsics), lens distortion and calibration, how photons become numbers, the steps from a raw picture to a photo (demosaicing, white balance, colour matrix, gamma), the rolling shutter, and the way back from a pixel into 3D with a known height or with two cameras.

## What is in this folder
| Path | What it does |
|---|---|
| `code/project_points.py` | Projects a traffic cone into a picture, bends the point like a lens, removes the bend, and brings the pixel back into 3D. Also repeats every small calculation of the video. |
| `code/formulas_in_code.py` | Every formula of the video in a few lines of NumPy: field of view, projection with K, R and t, noise, gamma, and distance from two cameras. |
| `code/calibrate_camera.py` | Measures a real camera with 13 photos of a chessboard. Works with your own photos too. |
| `code/raw_to_photo.py` | Takes real, unprocessed sensor numbers and saves a picture after every step. |
| `data/opencv_calibration_samples/`, `data/raw_crop.npz` | The chessboard photos and a piece of a real raw photo. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/project_points.py
python code/formulas_in_code.py
python code/calibrate_camera.py
python code/calibrate_camera.py --save straight
python code/raw_to_photo.py
```

Measure your own camera: print a chessboard with 9 x 6 inner corners, stick it on something flat, take 10 to 20 photos from different angles, and run `python code/calibrate_camera.py --photos my_folder`.

## Expected output
### `project_points.py`
```
1. Far away means small
-----------------------
a person of 2 m at 10 m: 0.2 x 1000 = 200 pixels
a person of 2 m at 20 m: 0.1 x 1000 = 100 pixels

2. Wide view and close view
---------------------------
focal length 1000 pixels, picture 1920 pixels wide: 88 degrees
focal length 4000 pixels, picture 1920 pixels wide: 27 degrees
crop factor 36 / 24 = 1.5, so 50 mm looks like 75 mm

3. A point becomes a pixel
--------------------------
K times the point: [11600.0, 6400.0, 10.0]
the cone lands on pixel [1160.0, 640.0]
K for the picture at half size: [[500.0, 0.0, 480.0], [0.0, 500.0, 270.0], [0.0, 0.0, 1.0]]
in the small picture the cone lands on [580.0, 320.0]

4. First move, then turn
------------------------
after the move: 4 m east, 1 m north of the camera
the camera looks east: 4 m ahead, 1 m to the left

5. The lens bends the picture
-----------------------------
half a focal length from the middle: 0.5 x 0.5 x -0.27 = -0.07, about 7 % towards the middle
the cone with this lens lands on [1157.3, 638.6]
after we remove the bend        [1160.0, 640.0]

6. And back into the world
--------------------------
pixel [1160.0, 640.0] at 10 m is the point [2.0, 1.0, 10.0]
two cameras 0.5 m apart, the object jumps 25 pixels: 20 m away
two cameras 0.5 m apart, the object jumps 50 pixels: 10 m away

7. The road and the triangle
----------------------------
a lane of 3.5 m,  10 m ahead:  350 pixels wide
a lane of 3.5 m,  20 m ahead:  175 pixels wide
a lane of 3.5 m,  50 m ahead:   70 pixels wide
a lane of 3.5 m, 100 m ahead:   35 pixels wide
camera 1.5 m high, 100 rows below the horizon: 15 m away

8. Small numbers with a large effect
------------------------------------
the camera turns by 1 degree: the picture moves 17 pixels, at 50 m that is 0.87 m
rolling shutter: 1000 rows x 20 millionths of a second = 0.02 s, a car at 72 km/h drives 0.4 m
```

### `formulas_in_code.py`
```
1. Field of view = 2 arctan(w / 2f)
-----------------------------------
f = 1000: 88 degrees
f = 4000: 27 degrees

2. Projection:  u = f X / Z + cx,  v = f Y / Z + cy
---------------------------------------------------
11600 6400 10
1160.0 640.0

3. From the world to the camera:  R (P - C)  =  R P + t
-------------------------------------------------------
[-1  0  4]
[ 2  0 -1]
[-1  0  4]

4. Noise = square root of the number of photons
-----------------------------------------------
   100 photons: +/-  10.0  = 10%
   400 photons: +/-  20.0  = 5%
 10000 photons: +/- 100.1  = 1%

5. Gamma:  s = 1.055 L^(1 / 2.4) - 0.055
----------------------------------------
118
0.18
0.84
4.6

6. Stereo:  Z = f B / d
-----------------------
jump 100: 5.0 m, one pixel wrong: 5.1 m
jump 25: 20.0 m, one pixel wrong: 20.8 m
```

### `calibrate_camera.py`
```
13 photos with 54 corners each: 702 corners

focal length     : 536 and 536 pixels
principal point  : 342, 236  (the picture is 640 x 480)
radial distortion: -0.27  (the first of five numbers)

reprojection error: 0.41 pixels (the smaller, the better)
```

### `raw_to_photo.py`
```
1_raw.png              (640, 960)       one number per pixel, no colour
2_demosaiced.png       (640, 960, 3)    three numbers per pixel, with a green shade
3_white_balance.png    (640, 960, 3)    red x 2.29, blue x 1.23
4_colour_matrix.png    (640, 960, 3)    each colour mixed with the small table
5_gamma.png            (640, 960, 3)    the finished photo

grey card: 46 without gamma, 118 with gamma
a number twice as large (118 to 236) means 4.7 times the light
```

## The words of this video
| Word | Meaning |
|---|---|
| focal length | how strongly the camera enlarges; here it is counted in pixels |
| principal point | the pixel in the middle, where the camera looks straight ahead |
| intrinsics (K) | the numbers that describe the inside of the camera |
| extrinsics (R and t) | which way the camera looks, and where it stands |
| distortion | the bend that a real lens adds; barrel or pincushion |
| reprojection error | the distance between a calculated corner and the corner in the photo |
| demosaicing | filling in the two colours that each pixel did not measure |
| gamma | the curve that gives more of the numbers to the dark parts |
| rolling shutter | the sensor reads row after row, so fast things lean over |
| disparity | how far a point jumps between the left and the right picture |

## The formulas of this video
| Formula | In words |
|---|---|
| `view = 2 x arctan(w / (2 f))` | how wide a camera sees |
| `u = f x X / Z + cx`, `v = f x Y / Z + cy` | the formula of every camera: divide by the distance, times the focal length, add the middle |
| `P in the camera = R (P - C) = R P + t`, with `t = -R C` | from the world to the camera: move and turn |
| `new r = r (1 + k r^2)` | how a lens bends the picture |
| `error = sqrt(average of distance^2)` | reprojection error: how well a calibration fits |
| `noise = sqrt(N)` | N photons go up and down by the square root of N |
| `s = 1.055 x L^(1 / 2.4) - 0.055` | gamma (sRGB): from light to the stored number |
| `Z = f x B / d` | distance from two cameras |
