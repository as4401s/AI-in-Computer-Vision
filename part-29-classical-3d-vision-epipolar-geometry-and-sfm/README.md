# AI in Computer Vision 29: Classical 3D Vision: Epipolar Geometry, SuperPoint plus LightGlue and COLMAP

Code for the twenty-ninth video of the course. We take normal photos, find out where every photo was taken, and build the place again in 3D.

## What the video covers
One pixel is a line in the room, the epipolar line, the essential and the fundamental matrix, the eight-point algorithm, points and descriptions (SIFT, SuperPoint), LightGlue, RANSAC, the four answers, triangulation, depth by hand, the missing size, the reprojection error, bundle adjustment, structure from motion with COLMAP, photo by photo (incremental) and all together (GLOMAP), uses for robots, cars and drones, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/photos.py` | Reads the photos of the desk, and fetches the drone film of the castle. |
| `code/epipolar.py` | Our own eight-point algorithm, RANSAC, the four answers and triangulation, in NumPy, on two real photos. |
| `code/matching.py` | SIFT against DISK with LightGlue, on eight pairs of photos. |
| `code/adjust.py` | A small bundle adjustment: we shake 12 cameras and 500 points, and bring them back. |
| `code/reconstruct.py` | COLMAP on 206 photos of a desk, or on 106 pictures from a drone film. Both ways: photo by photo, and all together. |
| `code/four_commands.py` | COLMAP in four commands, for a folder with your own photos. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python epipolar.py                       # needs the photos of the desk, see data/README.md
python matching.py
python reconstruct.py castle             # fetches the film; about ten minutes
python reconstruct.py desk               # about fifteen minutes
python adjust.py                         # needs the result of reconstruct.py desk
python four_commands.py ../data/my_photos
```

- `worked_examples.py` needs no network and no photos.
- The weights of DISK and LightGlue are fetched when you run `matching.py` for the first time (about 50 MB).

## Your own photos
Take 20 to 60 photos of one thing, for example a statue, a chair, or a corner of your room. Walk around it, and don't just turn on the spot. Every photo should share more than half of its picture with the photo before. Shiny things, white walls and moving people are hard.

## Licences (December 2026)
| Tool | Licence | Here |
|---|---|---|
| COLMAP and pycolmap 4.2.1 (with GLOMAP inside) | BSD 3-Clause | run |
| LightGlue | Apache 2.0 | run |
| DISK | Apache 2.0 | run |
| SIFT in OpenCV | Apache 2.0 | run |
| SuperPoint (the original weights) | only for research, not for products | explained, not run |

The weights are not stored in this repository.

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. A lost hiker and two friends. Anna stands at (0, 0), Ben stands 4 kilometres east of her, at (4, 0)
   the two lines meet at [3. 3.]: 3 kilometres east and 3 kilometres north of Anna

2. One pixel is a line in the room: points at three depths that fall on the same pixel
   0.2 metres to the right, 1 metres away:  0.2 / 1 = 0.2
   0.4 metres to the right, 2 metres away:  0.4 / 2 = 0.2
   0.8 metres to the right, 4 metres away:  0.8 / 4 = 0.2

3. The essential matrix by hand: the camera moves one step to the right and does not turn
   E =
[[ 0.  0.  0.]
 [ 0.  0. -1.]
 [ 0.  1.  0.]]
   the point [0.2 0.5] in photo 1 gives the line [ 0.  -1.   0.5] in photo 2
   [-0.3  0.5] in photo 2: q E p = 0.0   on the line: it fits
   [-0.3  0.7] in photo 2: q E p = -0.2   not on the line: a wrong pair

4. The fundamental matrix has 3 x 3 = 9 numbers. The scale does not matter, so 8 pairs of points are enough

5. RANSAC: half of the pairs are right, and we take eight by chance
   all eight are right in 1 of 256 tries.   With five pairs: 1 of 32
   to be 99 % sure with 8 pairs: 1177 tries
   to be 99 % sure with 5 pairs: 145 tries

6. Depth from two photos: the camera moves half a metre to the side, the lens has 500 pixels, the point jumps by 100 pixels
   500 x 0.5 / 100 = 2.5 metres away

7. The reprojection error: we saw the point at (100, 200), but our 3D point lands at (103, 204)
   3 pixels and 4 pixels: 5 pixels wrong

8. How many pairs of photos?
   10 photos: 10 x 9 / 2 = 45 pairs
   100 photos: 100 x 99 / 2 = 4950 pairs
   206 photos: 206 x 205 / 2 = 21115 pairs

9. Pause and try, one: the lens has 500 pixels, the camera moves 0.5 metres, and the point jumps by 50 pixels
   500 x 0.5 / 50 = 5 metres away

10. Pause and try, two: 5 photos of a statue, how many pairs?
   5 x 4 / 2 = 10 pairs

11. Question two: 6 pixels to the side and 8 pixels down
   10 pixels wrong
```

### `epipolar.py`
```
photo 1311868169.531434.png and photo 1311868172.031533.png: 201 pairs of SIFT points
RANSAC keeps 137 pairs and throws away 64
   8 points, with all pairs  turn wrong by 71.98 degrees, direction wrong by 115.09 degrees, 137 of 137 points in front of both cameras
   8 points, with RANSAC     turn wrong by  1.43 degrees, direction wrong by  1.47 degrees, 137 of 137 points in front of both cameras
   the camera really turned by 14.7 degrees and moved by 48 centimetres
triangulation: 137 points, median depth 2.09 metres
   compared with the depth sensor at 111 points: wrong by 19.5 centimetres (median)
```

### `matching.py`
```
right = closer than 3 pixels to the true epipolar line
photos 10 and 13: the camera turns by 6 degrees and moves by 26 centimetres
   SIFT               354 pairs,  291 right ( 82 %)   after RANSAC: turn wrong by   0.5 degrees, direction by   1.3
   DISK + LightGlue  1157 pairs, 1082 right ( 94 %)   after RANSAC: turn wrong by   0.9 degrees, direction by   4.9   (stopped after layer 7 of 9)
photos 10 and 15: the camera turns by 15 degrees and moves by 48 centimetres
   SIFT               201 pairs,   95 right ( 47 %)   after RANSAC: turn wrong by   1.4 degrees, direction by   1.5
   DISK + LightGlue   906 pairs,  560 right ( 62 %)   after RANSAC: turn wrong by   0.9 degrees, direction by   1.2   (stopped after layer 7 of 9)
photos 40 and 43: the camera turns by 15 degrees and moves by 22 centimetres
   SIFT               306 pairs,  229 right ( 75 %)   after RANSAC: turn wrong by   0.9 degrees, direction by   0.5
   DISK + LightGlue   766 pairs,  700 right ( 91 %)   after RANSAC: turn wrong by   1.5 degrees, direction by   9.9   (stopped after layer 7 of 9)
photos 40 and 45: the camera turns by 32 degrees and moves by 87 centimetres
   SIFT               101 pairs,    8 right (  8 %)   after RANSAC: turn wrong by 120.5 degrees, direction by  35.1
   DISK + LightGlue   121 pairs,   73 right ( 60 %)   after RANSAC: turn wrong by  32.1 degrees, direction by  17.0   (stopped after layer 6 of 9)
photos 80 and 85: the camera turns by 18 degrees and moves by 47 centimetres
   SIFT               150 pairs,   68 right ( 45 %)   after RANSAC: turn wrong by   0.2 degrees, direction by   2.8
   DISK + LightGlue   759 pairs,  714 right ( 94 %)   after RANSAC: turn wrong by   1.3 degrees, direction by   9.6   (stopped after layer 7 of 9)
photos 100 and 105: the camera turns by 17 degrees and moves by 50 centimetres
   SIFT               106 pairs,   34 right ( 32 %)   after RANSAC: turn wrong by   6.1 degrees, direction by  60.0
   DISK + LightGlue   578 pairs,  536 right ( 93 %)   after RANSAC: turn wrong by   0.6 degrees, direction by   4.2   (stopped after layer 7 of 9)
photos 120 and 125: the camera turns by 10 degrees and moves by 63 centimetres
   SIFT                56 pairs,   14 right ( 25 %)   after RANSAC: turn wrong by  12.6 degrees, direction by  75.8
   DISK + LightGlue   345 pairs,  203 right ( 59 %)   after RANSAC: turn wrong by   2.5 degrees, direction by  15.1   (stopped after layer 7 of 9)
photos 140 and 145: the camera turns by 25 degrees and moves by 59 centimetres
   SIFT               106 pairs,   56 right ( 53 %)   after RANSAC: turn wrong by   6.6 degrees, direction by  24.3
   DISK + LightGlue   600 pairs,  556 right ( 93 %)   after RANSAC: turn wrong by   0.7 degrees, direction by   1.5   (stopped after layer 7 of 9)
photos 10 and 15 in 3D, with the pairs of LightGlue
   906 pairs, RANSAC keeps 817, so there are 817 points in the room
   compared with a depth sensor at 584 points: 3.8 centimetres away (median)
```

### `adjust.py`
```
12 cameras with 6 numbers, 500 points with 3 numbers: 1572 unknown numbers; 2902 places in the photos
   shaken:        72.64 pixels wrong on average
   after step 1: 10.56
   after step 2:  1.00
   after step 3:  0.79
   after step 4:  0.79
   after step 5:  0.79
   after step 6:  0.79
   after step 7:  0.79
   after step 8:  0.79
```

### `reconstruct.py desk`
```
desk: 206 photos; SIFT points after 44 seconds
   all pairs: 206 x 205 / 2 = 21115, matched and verified with RANSAC after 626 seconds
   photo by photo    67 seconds, 206 photos have a place, 31645 points, 0.73 pixels wrong on average; the cameras are 0.5 centimetres from the truth (median of 153)
   all together      62 seconds, 206 photos have a place, 29510 points, 0.82 pixels wrong on average; the cameras are 0.5 centimetres from the truth (median of 153)
```

### `reconstruct.py castle`
```
castle: 106 photos; SIFT points after 109 seconds
   every picture with its neighbours, matched and verified with RANSAC after 147 seconds
   photo by photo   135 seconds, 106 photos have a place, 20640 points, 0.44 pixels wrong on average
   all together     228 seconds, 106 photos have a place, 23823 points, 0.43 pixels wrong on average
```

## Look twice
- A pair is "right" in `matching.py` when the point is closer than 3 pixels to the true epipolar line. The truth comes from cameras on the ceiling of the room. It is good, but not perfect, so some right pairs miss the 3 pixels.
- LightGlue does not win everywhere. With photos 40 and 43, SIFT finds the direction better (0.5 against 9.9 degrees), and with photos 40 and 45, both fail. In the video, we show photos 100 and 105, where SIFT has a hard time.
- From two photos, the points are only as good as the way between the cameras. With the pairs of SIFT, our points are 19.5 centimetres away from the depth sensor, and with LightGlue, 3.8 centimetres (median). With 206 photos and bundle adjustment, it gets much better.
- Photos alone never know the size. We compare with the truth after we have moved, turned and scaled the whole cloud.
- The castle has no truth to compare with. We only know that the points fit the photos, with 0.4 pixels on average.
- The times are from our own computer, without a graphics card. With one, matching is much faster.

## Reading list
- DeTone and others, SuperPoint: Self-Supervised Interest Point Detection and Description, CVPR Workshops 2018, https://arxiv.org/abs/1712.07629
- Lindenberger and others, LightGlue: Local Feature Matching at Light Speed, ICCV 2023, https://arxiv.org/abs/2306.13643
- Pan and others, Global Structure-from-Motion Revisited (GLOMAP), ECCV 2024, https://arxiv.org/abs/2407.20219
- Tyszkiewicz and others, DISK: Learning Local Features with Policy Gradient, NeurIPS 2020, https://arxiv.org/abs/2006.13566
- Schonberger and Frahm, Structure-from-Motion Revisited (COLMAP), CVPR 2016
- Hartley, In Defense of the Eight-Point Algorithm, IEEE TPAMI 1997
- Fischler and Bolles, Random Sample Consensus, Communications of the ACM 1981
- Lowe, Object Recognition from Local Scale-Invariant Features (SIFT), ICCV 1999
- Sturm and others, A Benchmark for the Evaluation of RGB-D SLAM Systems, IROS 2012
