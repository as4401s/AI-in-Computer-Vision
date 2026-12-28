# AI in Computer Vision 30: Visual Odometry and SLAM: How Robots and Drones Know Where They Are

Code for the thirtieth video of the course. A camera walks through an office. We find out where it is, picture by picture, and we draw a map. Then the camera comes back to an old place, and we correct everything.

## What the video covers
Drift by hand, visual odometry with features, direct visual odometry, keyframes, a small bundle adjustment, scale drift, loop closure, the pose graph, SLAM with its three parts, relocalisation, the IMU and visual-inertial fusion, sparse, dense and semantic maps, ORB-SLAM3, DROID-SLAM and newer systems, ATE and RPE, uses for robots, cars, drones and augmented reality, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/slam.py` | Our own small SLAM with one camera, in one file: follow corners, find the camera, keyframes, bundle adjustment, loop closure, pose graph, ATE and RPE. |
| `code/plot_way.py` | The trajectory plot: our way against the truth. |
| `code/direct.py` | The direct way: move the camera until the brightness fits. |
| `code/relocalise.py` | One single picture, and the whole map: where is the camera? |
| `code/fusion.py` | A small simulation: a camera, an IMU, and both together (Kalman filter). |
| `code/maps.py` | From a sparse map to a dense map with names (Mask R-CNN). |
| `code/drone.py` | The same visual odometry on the film of a drone. |

![Our way and the truth](data/trajectory.png)

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python slam.py                           # needs the film of the office, see data/README.md; about three minutes
python plot_way.py                       # after slam.py
python relocalise.py                     # after slam.py
python direct.py                         # needs the depth pictures, too
python maps.py                           # needs the depth pictures, too
python fusion.py                         # a simulation, no data needed
python drone.py                          # needs the film of the castle
```

Take another film: `slam.py` needs a folder with pictures in the right order, and the numbers of your lens (`K` at the top of the file). A film from your phone works, too, if you walk slowly and don't turn on the spot. For the size in metres, you need one length that you know.

## Licences (December 2026)
| Tool | Licence | Here |
|---|---|---|
| OpenCV | Apache 2.0 | run |
| COLMAP and pycolmap 4.2.1 (bundle adjustment) | BSD 3-Clause | run |
| Mask R-CNN in torchvision | BSD 3-Clause | run |
| ORB-SLAM3 | GPLv3 | explained, not run |
| DROID-SLAM | BSD 3-Clause | explained, not run (needs a graphics card with at least 8 GB) |
| MASt3R-SLAM | not for products (CC BY-NC-SA 4.0) | explained, not run |

The weights are not stored in this repository.

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. Drift: every step is wrong by 1 centimetre, always to the same side
   after 10 steps: 0.1 metres wrong
   after 100 steps: 1.0 metres wrong
   after 500 steps: 5.0 metres wrong

2. Direct: the pixel was 100, now it is 130. One pixel further to the right, it gets darker by 10
   (130 - 100) / 10 = 3 pixels to the right

3. Close the loop: four streets, and at the end, we should stand at the start again
   our map says: [0. 2.], so it is wrong by 2 metres
   every street takes one quarter of it: 0.5 metres; now we end at [0. 0.]

4. Scale drift: every room looks 5 percent larger than the one before
   after 5 rooms: 1.05 x 1.05 x 1.05 x 1.05 x 1.05 = 1.28

5. An IMU that measures 0.1 metres per second squared too much
   after 1 seconds: 0.5 x 0.1 x 1 x 1 = 0.05 metres wrong
   after 10 seconds: 0.5 x 0.1 x 10 x 10 = 5.00 metres wrong
   after 20 seconds: 0.5 x 0.1 x 20 x 20 = 20.00 metres wrong

6. ATE: four places are wrong by 1, 1, 3 and 5 centimetres
   squares [ 1  1  9 25], together 36, divided by 4 = 9, and the root is 3

7. RPE: we walk 100 cm in one second, but our map says 102 cm
   2 centimetres wrong in one second

8. Pause and try, one: a drone flies five equal parts in a circle, and the map says it ends 10 metres away from the start
   10 / 5 = 2 metres for every part

9. Pause and try, two: two places are wrong by 1 and 7 centimetres
   1 + 49 = 50, divided by 2 = 25, and the root is 5
```

### `slam.py`
```
2585 pictures, 87 seconds; the camera walked 22.1 metres
   picture  404: 25 keyframes, 2392 points
   picture  667: 50 keyframes, 4152 points
   picture  818: 75 keyframes, 5670 points
   picture 1001: 100 keyframes, 7090 points
   picture 1061: 125 keyframes, 7694 points
   picture 1170: 150 keyframes, 8715 points
   picture 1371: 175 keyframes, 10269 points
   picture 1732: 200 keyframes, 12482 points
   picture 1981: 225 keyframes, 14789 points
   picture 2118: 250 keyframes, 16077 points
   picture 2297: 275 keyframes, 17911 points
visual odometry: 110 seconds, 23 pictures per second, 293 keyframes, 19097 points
   visual odometry                  ATE  65.3 cm, the largest  164 cm;   RPE in one second  9.0 cm
loop: keyframe 271 (picture 2271) sees the place of keyframe 6 (picture 150) again: 213 pairs, 134 fit; everything looks 1.30 times as large as the first time
   after the pose graph             ATE  19.4 cm, the largest   51 cm;   RPE in one second  5.1 cm
726 points were there twice; bundle adjustment with 293 keyframes and 18307 points
   after bundle adjustment          ATE   8.2 cm, the largest   60 cm;   RPE in one second  5.3 cm
```

### `plot_way.py`
```
visual odometry alone      ATE  65.3 cm
after the pose graph       ATE  19.4 cm
after bundle adjustment    ATE   8.2 cm
saved: data/trajectory.png
```

### `direct.py`
```
pictures  202 and  205: the camera moved  3.5 cm; found with brightness, wrong by  0.3 cm and 0.45 degrees
pictures  202 and  210: the camera moved  9.4 cm; found with brightness, wrong by  1.2 cm and 0.83 degrees
pictures  426 and  429: the camera moved  2.5 cm; found with brightness, wrong by  0.1 cm and 0.35 degrees
pictures  426 and  434: the camera moved  6.5 cm; found with brightness, wrong by  0.9 cm and 0.54 degrees
pictures  660 and  663: the camera moved  2.7 cm; found with brightness, wrong by  1.3 cm and 0.83 degrees
pictures  660 and  668: the camera moved  7.1 cm; found with brightness, wrong by 10.4 cm and 2.90 degrees
pictures  886 and  889: the camera moved  2.3 cm; found with brightness, wrong by  0.4 cm and 0.23 degrees
pictures  886 and  894: the camera moved  5.4 cm; found with brightness, wrong by  1.2 cm and 0.56 degrees
pictures 1122 and 1125: the camera moved  2.8 cm; found with brightness, wrong by  0.1 cm and 0.30 degrees
pictures 1122 and 1130: the camera moved  8.1 cm; found with brightness, wrong by  0.1 cm and 0.12 degrees
pictures 1346 and 1349: the camera moved  2.5 cm; found with brightness, wrong by  0.2 cm and 0.22 degrees
pictures 1346 and 1354: the camera moved  6.5 cm; found with brightness, wrong by  0.2 cm and 0.16 degrees
pictures 1580 and 1583: the camera moved  1.4 cm; found with brightness, wrong by  0.1 cm and 0.12 degrees
pictures 1580 and 1588: the camera moved  4.1 cm; found with brightness, wrong by  6.4 cm and 3.28 degrees
pictures 1816 and 1819: the camera moved  2.9 cm; found with brightness, wrong by  0.2 cm and 0.19 degrees
pictures 1816 and 1824: the camera moved  8.1 cm; found with brightness, wrong by  0.4 cm and 0.33 degrees
pictures 2040 and 2043: the camera moved  3.1 cm; found with brightness, wrong by  0.3 cm and 0.27 degrees
pictures 2040 and 2048: the camera moved  8.6 cm; found with brightness, wrong by  5.7 cm and 1.63 degrees
pictures 2264 and 2267: the camera moved  3.2 cm; found with brightness, wrong by  0.3 cm and 0.31 degrees
pictures 2264 and 2272: the camera moved  9.0 cm; found with brightness, wrong by  0.4 cm and 0.08 degrees
3 pictures apart (0.1 s): moved 2.8 cm, wrong by 0.2 cm (median of 10)
8 pictures apart (0.3 s): moved 7.6 cm, wrong by 1.0 cm (median of 10)
```

### `relocalise.py`
```
the map knows 4356 descriptions
60 single pictures: 36 found their place; 3.1 cm from the truth (median), 94 % closer than 20 cm
```

### `fusion.py`
```
the IMU alone      on average   556.7 cm wrong; at the end  1653.3 cm; in the dark up to  421.4 cm
the camera alone   on average     3.5 cm wrong; at the end     6.4 cm; in the dark up to   29.4 cm
both together      on average     1.0 cm wrong; at the end     1.2 cm; in the dark up to    3.1 cm
```

### `maps.py`
```
1611563 pixels become 177748 cubes of 2 centimetres; the sparse map has 18371 points
   chair           11926 cubes
   dining table    11426 cubes
   tv               6017 cubes
   teddy bear       5747 cubes
   bottle           3885 cubes
   book             3365 cubes
   cup              2308 cubes
   keyboard         1464 cubes
   refrigerator     1401 cubes
   bowl              695 cubes
   mouse             235 cubes
```

### `drone.py`
```
355 pictures, 14 keyframes, 2603 points
compared with COLMAP: on average, the way is wrong by 0.9 % of its length
```

## Look twice
- This is a program for learning. It follows one film from the start to the end, and it looks for one loop, after the film is over. A real system does all of this at the same time, while the camera moves.
- One camera doesn't know metres. So we move, turn and scale our whole way before we compare it with the truth. This is normal for systems with one camera.
- After bundle adjustment, our way is wrong by 8 centimetres on average, but one place is still wrong by 60 centimetres. There, the camera looks at a teddy bear from very near, and only a few corners are left.
- ORB-SLAM2 with a depth camera is wrong by 1.0 centimetre on the same film (Table III of its paper). This is not the same task: it knows the depth of every pixel, and we don't.
- In `maps.py`, the network calls a grey cabinet a refrigerator. The map repeats the mistakes of the network.
- The castle has no truth to compare with. We compare with the answer of COLMAP from part 29.
- `fusion.py` is a simulation. The errors of its IMU are chosen by us, so that you can see the effect.

## Reading list
- Campos and others, ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM, IEEE T-RO 2021, https://arxiv.org/abs/2007.11898
- Teed and Deng, DROID-SLAM: Deep Visual SLAM for Monocular, Stereo, and RGB-D Cameras, NeurIPS 2021, https://arxiv.org/abs/2108.10869
- Mur-Artal and Tardos, ORB-SLAM2: An Open-Source SLAM System for Monocular, Stereo and RGB-D Cameras, IEEE T-RO 2017, https://arxiv.org/abs/1610.06475
- Engel and others, Direct Sparse Odometry, IEEE TPAMI 2018, https://arxiv.org/abs/1607.02565
- Murai and others, MASt3R-SLAM: Real-Time Dense SLAM with 3D Reconstruction Priors, CVPR 2025, https://arxiv.org/abs/2412.12392
- Maggio and others, VGGT-SLAM: Dense RGB SLAM Optimized on the SL(4) Manifold, 2025, https://arxiv.org/abs/2505.12549
- Sturm and others, A Benchmark for the Evaluation of RGB-D SLAM Systems, IROS 2012
