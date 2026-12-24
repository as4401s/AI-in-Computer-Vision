# AI in Computer Vision 8: Classical Features: Corners, SIFT, ORB and HOG

Code for the eighth video of the course. It finds the same place in two photos, joins three photos into a panorama, finds people, a face and a product without any neural network, builds a small 3D model from two photos, and lets a drone find itself on a map.

## What the video covers
Harris and Shi-Tomasi corners, scale space and the difference of Gaussians, SIFT (keypoint, orientation, descriptor), FAST, BRIEF and ORB, the Hamming distance, matching with the ratio test and RANSAC, homographies and panorama stitching, HOG with a linear classifier, Haar features, the integral image and the cascade of Viola and Jones, the bag of visual words, SLAM, structure from motion, document alignment, and the learned features of SuperPoint.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. |
| `code/corners.py` | The Harris score of every pixel of a real photo, the 595 best corners, and the method of Shi and Tomasi. |
| `code/sift_steps.py` | Scale space, the difference of Gaussians, the 26 neighbours, and the full SIFT. |
| `code/orb_match.py` | Two photos of the same street: ORB, the ratio test, and RANSAC. |
| `code/speed.py` | How fast are ORB and SIFT, and how much memory do they need? |
| `code/panorama.py` | Three photos of a national park become one wide picture. |
| `code/find_people.py` | HOG and a linear classifier find people on a street. |
| `code/statue_cascade.py` | The cascade of Viola and Jones finds the face of a statue. Every window is counted. |
| `code/visual_words.py` | A bag of visual words finds the right photo in an album. |
| `code/two_photos_3d.py` | From two photos to a small 3D model, the first step of structure from motion. |
| `code/find_box.py` | Find a product in a mess of boxes from one photo. |
| `code/straighten_form.py` | Pull the photo of a tilted form flat again. |
| `code/old_and_learned.py` | ORB, SIFT and the learned SuperPoint, in daylight and in the dark. Needs PyTorch and the SuperPoint repository. |
| `code/drone_position.py` | A drone without navigation satellites finds itself on a map. |
| `code/other_year.py` | The same land two years later: where the old methods break. |
| `data/` | The photos and the ready cascade. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/corners.py
python code/sift_steps.py
python code/orb_match.py
python code/speed.py
python code/panorama.py
python code/find_people.py
python code/statue_cascade.py
python code/visual_words.py
python code/two_photos_3d.py
python code/find_box.py
python code/straighten_form.py
python code/old_and_learned.py ../../SuperPoint
python code/drone_position.py
python code/other_year.py
```

The pictures are saved in `data/`. `statue_cascade.py` needs about ten seconds, because it counts every window. Only `old_and_learned.py` needs more: clone the repository `rpautrat/SuperPoint` from GitHub (MIT licence, the weights are inside) and give the script its folder.

## Expected output
### `worked_examples.py`
```
flat    det 0  trace 0  Harris 0.0  smaller eigenvalue 0
edge    det 0  trace 10  Harris -5.0  smaller eigenvalue 0
corner  det 80  trace 18  Harris 63.8  smaller eigenvalue 8
differences: [0, 70, 0, 0]  squared and added: 4900
neighbours: 26  numbers: 128
length 5.0 -> [0.6 0.8]   twice as bright: [0.6 0.8]
different bits: 00100100 -> 2
bytes per descriptor: SIFT 512  ORB 32
30 / 80 = 0.38  keep
60 / 63 = 0.95  throw away
50% good pairs: all four good 0.0625  tries 72
75% good pairs: all four good 0.3164  tries 13
angle 35: bin 20-40 centre 30 gets 6, the next one gets 2
HOG numbers: 105 blocks x 4 cells x 9 directions = 3780
score: 1.0
integral image: [[1, 3, 6], [5, 12, 21], [12, 27, 45]]
sum of the lower right 2 x 2: 28
ten stages: faces kept 0.90, other windows left 0.0010
```

### `corners.py`
```
pixels: 520800  corners: 595
wall   at x=700 y= 60: large 0.00  small 0.00  Harris score +0.00
edge   at x=528 y=468: large 1.55  small 0.00  Harris score -0.12
corner at x=791 y=261: large 1.21  small 0.99  Harris score +0.96
Shi and Tomasi in OpenCV: 500 corners
saved data/corners_building.png
```

### `sift_steps.py`
```
blur: [1.6, 2.0, 2.5, 3.2, 4.0, 5.1, 6.4, 8.1, 10.2]
stack of differences: (8, 563, 751)
blur  2.0: 139 places
blur  2.5: 80 places
blur  3.2: 54 places
blur  4.0: 54 places
blur  5.1: 39 places
blur  6.4: 23 places
all together: 389
SIFT keypoints: 1859 1587  descriptors: (1859, 128)
the strongest one: place (747, 110), size 2.8, angle 264 degrees
after the ratio test: 278  RANSAC keeps: 139
```

### `orb_match.py`
```
keypoints: 1998 1994  descriptors: (1998, 32) uint8
after the ratio test: 164
RANSAC keeps: 123
distances of the first six: [(53, 62), (67, 77), (46, 52), (79, 80), (60, 61), (42, 47)]
saved data/matches_street.jpg
```

### `speed.py`
```
ORB  find and describe   14 ms  match   23 ms  bytes 127,744
SIFT find and describe  186 ms  match   41 ms  bytes 1,764,352
```

### `panorama.py`
```
matches: 525  kept by RANSAC: 510
matches: 463  kept by RANSAC: 453
one photo: (477, 720, 3)  panorama: (620, 1560, 3)
the table of the left photo:
[[ 1.210500e+00 -3.530000e-02 -4.529415e+02]
 [ 1.024000e-01  1.164900e+00 -8.058120e+01]
 [ 3.000000e-04  0.000000e+00  1.000000e+00]]
saved data/panorama.jpg
```

### `find_people.py`
```
numbers per window: 3780  weights: 3781
street_200 people found: 2  scores: [0.9, 4.0]
street_600 people found: 3  scores: [3.4, 2.4, 1.4]
by hand: 3.6
saved data/people_street_200.jpg and data/people_street_600.jpg
```

### `statue_cascade.py`
```
sum of 3,600 pixels: 792773  with four numbers: 792773
stages: 20  tests per stage: [3, 9, 14, 19, 19, 27, 31, 39, 45, 47, 53, 67, 63, 71, 75, 78, 91, 97, 90, 109]  all tests: 1047
more than 4 votes: [((316, 43, 78, 78), 13), ((447, 193, 42, 42), 5), ((421, 471, 47, 47), 5)]
more than 5 votes: [((316, 43, 78, 78), 13)]
windows: 2792114
left after stage 1, 2, 3, 5, 10, 20: [1870578, 1076738, 556806, 241318, 14128, 73]
tests per window: 26.6 instead of 1047
saved data/face_statue.jpg
```

### `visual_words.py`
```
photos: 18  descriptors: 13166
dictionary: (200, 128)
street       0.81
butterfly    0.53
arch         0.53
box          0.50
petra        0.44
```

### `two_photos_3d.py`
```
pairs after the ratio test: 1112  agree: 869  in front of both cameras: 867
the camera turned by 24.9 degrees
distance of the points: near 1.7, middle 3.8, far 6.2 steps
saved data/street.ply
```

### `find_box.py`
```
pairs: 53  agree: 48
outline: [[118, 161], [289, 175], [270, 300], [91, 271]]
saved data/box_found.png and data/box_straight.png
```

### `straighten_form.py`
```
pairs: 182  agree: 52
largest error at the four corners: 2.23 pixels
saved data/form_photo.jpg and data/form_flat.jpg
```

### `old_and_learned.py`
```
SuperPoint parameters: 1,304,067
daylight        ORB        pairs 352, right 198
daylight        SIFT       pairs 460, right 248
daylight        SuperPoint pairs 473, right 338
dark and noisy  ORB        pairs 342, right 166
dark and noisy  SIFT       pairs 342, right 130
dark and noisy  SuperPoint pairs 350, right 151
```

### `drone_position.py`
```
map: 1499 x 790 metres, 12000 keypoints
picture  0: 131 pairs, 119 agree, error 0.14 m
picture 15: 96 pairs, 82 agree, error 0.09 m
picture 30: 422 pairs, 415 agree, error 0.18 m
picture 45: 400 pairs, 392 agree, error 0.45 m
found within 5 metres: 60 of 60,  typical error 0.23 m,  largest 1.01 m
```

### `other_year.py`
```
ORB  in the same photo: 9 of 9,  two years later: 1 of 9
SIFT in the same photo: 9 of 9,  two years later: 3 of 9
```

The times of `speed.py` depend on your computer. Other versions of OpenCV can give slightly different numbers.

## The formulas of this video
| Formula | In words |
|---|---|
| `E(u, v) = sum((I(x + u, y + v) - I(x, y))^2)` | how much does the window change if we push it a little? |
| `M = [[A, B], [B, C]]`, `A = sum(Gx^2)`, `B = sum(Gx Gy)`, `C = sum(Gy^2)` | the change in all directions, in three numbers |
| `R = A C - B^2 - k (A + C)^2` | the score of Harris: large at a corner, negative at an edge, zero on a wall |
| `R = min(l1, l2)` | the score of Shi and Tomasi: the weaker one of the two directions |
| `D = G(k sigma) - G(sigma)` | the difference of Gaussians shows what disappears between two blurs |
| `best / second best < 0.75` | the ratio test: keep a pair only if the best partner is clearly better |
| `N = log(1 - p) / log(1 - w^4)` | how many tries RANSAC needs, if w is the share of good pairs |
| `score = sum(w x) + b` | the linear classifier: larger than zero means person |
| `sum = D - B - C + A` | the sum of any rectangle with four numbers of the integral image |

## The words of this video
| Word | Meaning |
|---|---|
| corner | a place where every small push of the window changes the picture |
| keypoint | a special place with a position and a size, easy to find again |
| descriptor | a list of numbers or bits, the fingerprint of a keypoint |
| scale space | the same photo with more and more blur, one picture for every size |
| matching | looking for the most similar descriptor in the other photo |
| RANSAC | try a few pairs by chance, count who agrees, keep the best try |
| homography | nine numbers that move, turn, zoom and tilt a flat picture |
| HOG | histogram of oriented gradients: which way do the edges run in every cell? |

## Read more
- D. G. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", International Journal of Computer Vision, 2004
- N. Dalal and B. Triggs, "Histograms of Oriented Gradients for Human Detection", CVPR 2005
- E. Rublee, V. Rabaud, K. Konolige and G. Bradski, "ORB: an efficient alternative to SIFT or SURF", ICCV 2011
