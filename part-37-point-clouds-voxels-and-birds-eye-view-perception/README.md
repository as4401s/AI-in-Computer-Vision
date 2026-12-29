# AI in Computer Vision 37: 3D Point Clouds, Voxels and Bird's-Eye-View Perception

Code for the thirty-seventh video of the course. How does a car turn eight cameras and a spinning laser into one top-down map of the road?

## What the video covers
Why a car wants a map from above (bird's-eye view, BEV), point clouds, PointNet and PointNet++, voxels, Point Transformer V3 with one long line through all points (a space-filling curve), Lift-Splat-Shoot by hand and in Python, BEVFormer with spatial cross-attention and temporal self-attention, a test with cameras, with the laser and with both, 3D semantic occupancy, a warehouse, a robot arm, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/lift_splat.py` | Lift and splat, and the small map network. Prints the shape after every step. |
| `code/lidar_bev.py` | The points of the laser become a map from above. |
| `code/zorder.py` | One long line through all points, and how much faster it is than a search. |
| `code/pandaset.py` | Reads single streets of PandaSet from the internet, without the whole 44 GB. |
| `code/prepare.py` | Makes the training samples: features of the photos, the laser from above, cars and road. |
| `code/train_bev.py` | Trains three small networks: cameras, laser, both. |
| `code/test_bev.py` | Near and far, and with cameras that are turned by 2 degrees. |
| `code/prepare_points.py`, `code/point_labels.py` | What is every point? Every point alone, with its neighbours, or along the line. |
| `code/occupancy.py` | A whole street in voxels, with a name for every voxel. |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python lift_splat.py            # a few seconds, uses data/street.npz
python lidar_bev.py
python zorder.py
python occupancy.py             # reads one street from the internet

python prepare.py               # reads 76 streets, about one hour and 300 MB
python train_bev.py cameras 2400
python train_bev.py laser 2400
python train_bev.py both 2400
python test_bev.py

python prepare_points.py        # about 10 to 20 minutes
python point_labels.py alone
python point_labels.py neighbours
python point_labels.py line 750
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. The order of the points must not matter
   three points with three numbers each, in all 6 orders. The largest numbers are always {(4, 5, 6)}
2. How many voxels?
   100 m x 100 m x 5 m in boxes of 10 cm: 1000 x 1000 x 50 = 50,000,000
3. The number of a cell on the line (Z-order)
   x = 2 = 10, y = 3 = 11: the bits take turns -> 1110 = 14
   x = 3 = 11, y = 1 = 01: the bits take turns -> 0111 = 7
   a map of 4 x 4 cells:
      10 11 14 15
       8  9 12 13
       2  3  6  7
       0  1  4  5
4. Lift: the features go to every distance, as strong as the probability there
   probabilities for 10, 11 and 12 metres: [0.1 0.7 0.2]   feature: [10  4]
    [[1.0, 0.4], [7.0, 2.8], [2.0, 0.8]]
5. Splat: in which cell of the map is this place? 100 m x 100 m, cells of half a metre: 200 x 200
   12.3 m to the right:  (12.3 + 50) / 0.5 = 124.6 -> column 124
   20 m to the front:    (20 + 50) / 0.5 = 140   -> row 140
   10 m to the left:     (-10 + 50) / 0.5 = 80  -> column 80
6. How good is the map? The common area divided by the whole area (IoU)
   30 cells are in both, 20 only in our map, 10 only in the truth: 30 / 60 = 0.5
7. A camera that is turned by a small angle
   1 degrees, at 40 metres: 40 x tan(1) = 0.7 m
   2 degrees, at 40 metres: 40 x tan(2) = 1.4 m
```

### `lift_splat.py`
```
features of the photos      (6, 96, 22, 40) = 6 cameras, 96 numbers, 22 x 40 patches
lifted                      (6, 32, 48, 22, 40) = 32 numbers at 48 distances
places in the air           253,440 of them on the map: 127,950
splatted                    (32, 200, 200) = 32 numbers for every cell of the map
car? road?                  (1, 2, 200, 200)
learned numbers: lift 121,168 + map 992,138 = 1,113,306
```

### `lidar_bev.py`
```
110,545 points in one turn of the laser
cells of 0.5 m: 200 x 200 = 40,000, with a point: 7,932 (19.8%)
cells of 0.1 m: 1000 x 1000 = 1,000,000, with a point: 38,698 (3.9%)
voxels of 0.1 m: 1000 x 1000 x 50 = 50,000,000, with a point: 63,270 (0.13%)
```

### `zorder.py`
```
182,039 points
search the 16 nearest neighbours of every point:  301 ms
sort along the line, cut into pieces of 1,024:     17 ms   (18 times faster)
177 pieces. Half of all points are nearer than 2.0 m to the middle of their piece
without sorting: 19.0 m
```

### `occupancy.py`
```
13,815,720 points from 80 turns of the laser
a room of 310 x 534 x 67 voxels of 0.4 m, 156,184 of 11,091,180 are not empty (1.4%)
{'road': 33770, 'sidewalk': 9333, 'plants': 41194, 'building': 43721, 'vehicle': 23768, 'person': 708, 'other': 3690}
```

### `train_bev.py cameras 2400`
```
cameras: 1,113,306 learned numbers, 556 moments for training, 56 from 7 other streets for the test
step   200    137 s   mistake 0.924   IoU of the cars on new streets 0.000
step   400   1134 s   mistake 0.633   IoU of the cars on new streets 0.154
step   600   1231 s   mistake 0.586   IoU of the cars on new streets 0.179
step   800   1345 s   mistake 0.556   IoU of the cars on new streets 0.187
step  1000   1444 s   mistake 0.520   IoU of the cars on new streets 0.184
step  1200   1555 s   mistake 0.516   IoU of the cars on new streets 0.202
step  1400   1656 s   mistake 0.497   IoU of the cars on new streets 0.220
step  1600   1776 s   mistake 0.477   IoU of the cars on new streets 0.212
step  1800   1886 s   mistake 0.472   IoU of the cars on new streets 0.222
step  2000   2009 s   mistake 0.458   IoU of the cars on new streets 0.226
step  2200   2134 s   mistake 0.448   IoU of the cars on new streets 0.225
step  2400   2242 s   mistake 0.447   IoU of the cars on new streets 0.227
cameras {'day': 0.212, 'night': 0.275}
```

### `train_bev.py laser 2400`
```
laser: 966,938 learned numbers, 556 moments for training, 56 from 7 other streets for the test
step   200     58 s   mistake 0.548   IoU of the cars on new streets 0.000
step   400    118 s   mistake 0.318   IoU of the cars on new streets 0.234
step   600    188 s   mistake 0.281   IoU of the cars on new streets 0.335
step   800    259 s   mistake 0.265   IoU of the cars on new streets 0.454
step  1000    321 s   mistake 0.239   IoU of the cars on new streets 0.433
step  1200    389 s   mistake 0.234   IoU of the cars on new streets 0.422
step  1400    576 s   mistake 0.217   IoU of the cars on new streets 0.499
step  1600    877 s   mistake 0.204   IoU of the cars on new streets 0.506
step  1800    975 s   mistake 0.199   IoU of the cars on new streets 0.519
step  2000   1047 s   mistake 0.193   IoU of the cars on new streets 0.512
step  2200   1115 s   mistake 0.180   IoU of the cars on new streets 0.523
step  2400   1185 s   mistake 0.179   IoU of the cars on new streets 0.521
laser {'day': 0.522, 'night': 0.519}
```

### `train_bev.py both 2400`
```
both: 1,126,506 learned numbers, 556 moments for training, 56 from 7 other streets for the test
step   200    356 s   mistake 0.896   IoU of the cars on new streets 0.000
step   400    529 s   mistake 0.538   IoU of the cars on new streets 0.387
step   600    770 s   mistake 0.492   IoU of the cars on new streets 0.424
step   800    919 s   mistake 0.462   IoU of the cars on new streets 0.465
step  1000   1176 s   mistake 0.427   IoU of the cars on new streets 0.482
step  1200   1313 s   mistake 0.418   IoU of the cars on new streets 0.496
step  1400   1465 s   mistake 0.402   IoU of the cars on new streets 0.507
step  1600   1603 s   mistake 0.387   IoU of the cars on new streets 0.515
step  1800   1742 s   mistake 0.379   IoU of the cars on new streets 0.529
step  2000   1871 s   mistake 0.368   IoU of the cars on new streets 0.533
step  2200   2001 s   mistake 0.359   IoU of the cars on new streets 0.533
step  2400   2140 s   mistake 0.358   IoU of the cars on new streets 0.531
both {'day': 0.526, 'night': 0.553}
```

### `test_bev.py`
```
cameras  up to 20 m: 0.48   20 to 35 m: 0.24   beyond 35 m: 0.09   everywhere: 0.23
         all cameras turned by 2 degrees: 0.19
laser    up to 20 m: 0.61   20 to 35 m: 0.55   beyond 35 m: 0.46   everywhere: 0.52
both     up to 20 m: 0.65   20 to 35 m: 0.56   beyond 35 m: 0.46   everywhere: 0.53
```

### `point_labels.py alone`
```
alone: 26,695 learned numbers, 276 moments for training, 28 from other streets for the test
step   250     9 s   right: 51.1%   mean IoU 0.173
step   500    18 s   right: 57.4%   mean IoU 0.199
step   750    27 s   right: 58.3%   mean IoU 0.217
step  1000    35 s   right: 58.0%   mean IoU 0.205
step  1250    43 s   right: 58.0%   mean IoU 0.217
step  1500    52 s   right: 59.4%   mean IoU 0.234
{'road': 0.747, 'sidewalk': 0.003, 'plants': 0.08, 'building': 0.328, 'vehicle': 0.41, 'person': 0.0, 'other': 0.067}
```

### `point_labels.py neighbours`
```
neighbours: 183,495 learned numbers, 276 moments for training, 28 from other streets for the test
step   250    16 s   right: 52.2%   mean IoU 0.192
step   500    31 s   right: 66.3%   mean IoU 0.322
step   750    47 s   right: 69.3%   mean IoU 0.363
step  1000    62 s   right: 73.3%   mean IoU 0.431
step  1250    78 s   right: 73.8%   mean IoU 0.433
step  1500    94 s   right: 74.7%   mean IoU 0.433
{'road': 0.824, 'sidewalk': 0.273, 'plants': 0.395, 'building': 0.596, 'vehicle': 0.69, 'person': 0.0, 'other': 0.255}
```

### `point_labels.py line 750`
```
line: 309,191 learned numbers, 276 moments for training, 28 from other streets for the test
step   250   319 s   right: 57.2%   mean IoU 0.223
step   500   700 s   right: 65.1%   mean IoU 0.296
step   750  1032 s   right: 70.2%   mean IoU 0.355
{'road': 0.824, 'sidewalk': 0.152, 'plants': 0.255, 'building': 0.494, 'vehicle': 0.6, 'person': 0.0, 'other': 0.164}
```

## Look twice
- These networks are tiny, and they learned from only 69 streets. The networks of the papers are much larger and see hundreds of streets.
- The photos go through DINOv2 small first (Apache 2.0). Its weights stay as they are. Only the part after it learns.
- We give our camera network a hint in the training: the distance that the laser saw in every patch. This idea comes from BEVDepth (Li and others, 2023). The first Lift-Splat-Shoot learned without it.
- The video says that 62 and 82 percent of the points are right in its street (within 40 metres). On all seven test streets together, it is 59 and 75 percent, see above.
- Our two night streets are not harder than the day streets for the cameras. They have other cars at other places, so this is not a fair comparison of day and night.
- The third network of `point_labels.py` shows the idea of Point Transformer V3 with four small blocks. We trained it for only 750 steps, so its result is not a fair comparison with the second network.
- `train_bev.py` ran beside other programs, so some of the times above are too long.
- `zorder.py` compares two ways to group points on a normal processor. The numbers of the paper (3 times faster, 10 times less memory) are for whole networks on a graphics card.

## Sources
- Philion and Fidler, Lift, Splat, Shoot, ECCV 2020: https://arxiv.org/abs/2008.05711
- Li and others, BEVFormer, ECCV 2022: https://arxiv.org/abs/2203.17270
- Wu and others, Point Transformer V3, CVPR 2024: https://arxiv.org/abs/2312.10035
- Qi and others, PointNet, CVPR 2017: https://arxiv.org/abs/1612.00593
- Qi and others, PointNet++, NeurIPS 2017: https://arxiv.org/abs/1706.02413
- Li and others, BEVDepth, AAAI 2023: https://arxiv.org/abs/2206.10092
- Tian and others, Occ3D, NeurIPS 2023: https://arxiv.org/abs/2304.14365
