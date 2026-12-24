# AI in Computer Vision 5: Beyond the Camera

Code for the fifth video of the course. It turns a depth map and a real LiDAR recording into points in space, simulates a car radar, reads the temperatures of a cup of tea, projects laser points into a picture, and trains a small PointNet.

## What the video covers
Depth from two cameras, structured light, time of flight and the phase of a light wave, depth maps and point clouds, LiDAR (range image, azimuth and elevation, intensity, weak points), PointNet, radar (chirp, range resolution, Doppler effect, range-Doppler map), light that we can't see (Wien's law, thermal images, NDVI, hyperspectral images, polarisation), pictures of the inside of the body (X-ray, CT, MRI, ultrasound, PET, microscope), calibration, time synchronisation, and early, mid and late sensor fusion.

## What is in this folder
| Path | What it does |
|---|---|
| `code/depth_to_cloud.py` | Turns a real photo of a desk and its depth map into 248,250 coloured points. |
| `code/lidar_street.py` | Turns one full turn of a real LiDAR into 107,532 points, and draws the street from above. |
| `code/radar_simulation.py` | Simulates 128 chirps and finds a car, a person and a wall with two Fourier transforms. |
| `code/cup_temperature.py` | Asks a real thermal image for temperatures and marks the hot tea with one comparison. |
| `code/project_points.py` | Projects the laser points into a camera picture, and turns the LiDAR by one degree. |
| `code/train_pointnet.py` | Trains a small PointNet on simulated things and tries it on the real street. |
| `data/` | The desk, the street, and the cup. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/depth_to_cloud.py
python code/lidar_street.py
python code/radar_simulation.py
python code/cup_temperature.py
python code/project_points.py
python code/train_pointnet.py
```

The first two scripts save `.ply` files. You can walk through the points with a free viewer such as MeshLab or CloudCompare. Start with the street.

## Expected output
### `depth_to_cloud.py`
```
(248250, 3)
no answer: 19.2 % of the pixels
nearest point: 1.46 m, farthest: 9.33 m
saved data/desk.ply
```

### `lidar_street.py`
```
(107532, 3)
no answer: 18.0 % of the pixels
height of the road: -1.99 m
saved data/street.ply and data/street_from_above.png
```

### `radar_simulation.py`
```
one step: 15 cm and 0.42 m/s
found:  45.0 m,    0.0 m/s
found:  30.0 m,  -15.2 m/s
found:  12.0 m,    1.7 m/s
difference of the tones: 6.67 million hertz -> 30.0 m
Doppler shift: 7,705 hertz -> 15.0 m/s
```

### `cup_temperature.py`
```
size: (320, 240)  coldest: 25.6  warmest: 60.2
lower part of the cup: 57.1
upper part of the cup: 29.4
pixels of hot tea: 4802
saved data/hot_tea.png
sun       0.50 millionths of a metre
skin      9.47 millionths of a metre
hot tea   8.78 millionths of a metre
```

### `project_points.py`
```
points in the picture: 19094 of 107532
point: [ -1.32 -10.69  -1.38] m
pixel: [641.7 470.6]
one degree wrong: 17.6 pixels, 87 cm at 50 m
saved data/points_in_the_picture.png
```

### `train_pointnet.py`
```
first layer: 256 parameters
network    : 58308 parameters
round  1: loss 0.015, simulated test 100.0 %
round  7: loss 0.000, simulated test 99.8 %
round 13: loss 0.000, simulated test 100.0 %
round 19: loss 0.000, simulated test 100.0 %
round 25: loss 0.000, simulated test 100.0 %
same answer after mixing the points: True
car_1      -> car    100 %
car_2      -> car    100 %
car_3      -> car    100 %
car_4      -> car    100 %
pole       -> pole   100 %
litter_bin -> person 100 %
```

The last line is a mistake, and a good lesson: the network knows only four answers, and a litter bin is not one of them. The training uses random numbers, so your loss can look a little different.

## The formulas of this video
| Formula | In words |
|---|---|
| `Z = f x B / d` | two cameras: focal length times the space between them, divided by the jump |
| `error = Z^2 / (f x B) x e` | twice as far, four times the error |
| `d = c x t / 2` | time of flight: there and back, so divide by two |
| `largest distance = c / (2 x f)` | after one full wave, the phase starts again |
| `X = (u - cx) x Z / f` | from the pixel and the distance to a place in the room |
| `x = r cos(el) cos(az)`, `y = r cos(el) sin(az)`, `z = r sin(el)` | from two angles and a distance to a point |
| `R = c x fd x T / (2 x B)` | radar: the difference of the tones gives the distance |
| `smallest step = c / (2 x B)` | more bandwidth, finer ruler |
| `v = wavelength x change of the tone / 2` | the Doppler effect gives the speed |
| `wavelength = 2900 / T` | Wien's law: the colder, the longer the wave (micrometres, kelvin) |
| `NDVI = (NIR - red) / (NIR + red)` | close to 1 for healthy plants, close to 0 for bare soil |
| `I = I0 x cos^2(angle)` | light behind a polarisation filter |
| `I = I0 x e^(-mu x)` | X-rays: every centimetre keeps the same part |
| `pixel = K (R x point + t)` | from the LiDAR into the picture |

## The words of this video
| Word | Meaning |
|---|---|
| active sensor | brings its own light or signal: LiDAR, radar, ultrasound |
| depth map | a picture where every pixel is a distance |
| point cloud | many points in space, without any order |
| azimuth, elevation | the direction around us, and the angle up or down |
| chirp | a radar tone that goes up |
| Doppler effect | the tone changes when the thing moves |
| calibration | finding out how two sensors sit next to each other |
| sensor fusion | joining the senses: early (data), mid (feature maps), late (decisions) |
