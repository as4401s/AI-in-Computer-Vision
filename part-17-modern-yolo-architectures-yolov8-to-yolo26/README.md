# AI in Computer Vision 17: Modern YOLO Architectures, From YOLOv8 to NMS-Free YOLO26

Code for the seventeenth video of the course. How can a detector find every object in a video in a few milliseconds, with no clean-up step at the end? We read the structure of a small YOLO network block by block, look at how it writes a box, and see how two heads make non-maximum suppression unnecessary.

## What the video covers
The YOLO family from 2015 to 2026, the backbone (CSP idea, C2f, C3k2, SPPF, attention), the neck (feature pyramid from top to bottom and back again, PAN-FPN), the decoupled head, distribution focal loss, the task-aligned assigner, one answer or many answers per object, consistent dual label assignment, progressive loss balancing (ProgLoss), small-target-aware label assignment (STAL), speed, and tests on a conveyor belt, a street, a view from a car, from above, and in a warehouse.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. Needs only NumPy. |
| `code/structure.py` | The shape after every block of YOLO26n, and the parameters of backbone, neck and head for YOLOv8n, YOLO11n and YOLO26n. No download. |
| `code/blocks.py` | Bottleneck, C2f, C3k2 and SPPF in plain PyTorch. |
| `code/dfl.py` | Distribution focal loss: how YOLOv8 writes one side of a box as 16 probabilities. |
| `code/assigner.py` | The task-aligned assigner from scratch, on a real car. |
| `code/two_heads.py` | Both heads of YOLO26n on four photos and on the 128 photos of COCO128. Also for your own photo. |
| `code/small_targets.py` | How many real objects fall between the places, and what STAL changes. |
| `code/speed.py` | How long the clean-up takes, with and without NMS. |
| `code/nms_free.py` | The shortest complete example: find objects without NMS. Also for your own photo. |
| `code/video.py` | A conveyor belt with fruit. Also for your own video. |
| `code/yolo_tools.py` | Helpers: load a network, prepare a photo, read both heads. |
| `data/` | Three photos and the labels of four COCO photos. The COCO photos and the belt video are downloaded in the first run. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. No graphics card is needed. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/structure.py
python code/blocks.py
python code/dfl.py
python code/assigner.py
python code/two_heads.py
python code/small_targets.py
python code/speed.py
python code/nms_free.py
python code/nms_free.py my_photo.jpg
python code/video.py
```

- `worked_examples.py`, `structure.py` and `blocks.py` need no download.
- The other scripts download small trained networks once (about 5 MB each), and COCO128 (7 MB).
- The scripts read some inner parts of the package `ultralytics`. They were tested with version 8.4.254. If a later version changes these parts, install this one: `pip install ultralytics==8.4.254`.
- **Good to know:** in this version, YOLO26 uses its first head and NMS if you say nothing. `nms=False` switches to the second head, without NMS.

## Licence of the networks
The code in this folder is our own. The package `ultralytics` and the trained YOLO weights have the licence AGPL-3.0. They are fine for learning. If you want to use them in a closed product, read their licence first. The weights are not stored in this repository.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
--- One convolution block: 3 channels in, 16 out, a window of 3 x 3
3 x 16 x 3 x 3 = 432, plus 2 x 16 = 32, together 464

--- Two plain bottlenecks against the shared way (128 channels)
plain 590,848   C2f 197,632   C3k2 123,776
C2f has 3.0 times fewer than plain, C3k2 has 37% fewer than C2f

--- How many places? (picture 640 x 640)
6,400 + 1,600 + 400 = 8,400 places, times 84 numbers = 705,600
pause and try: 640 divided by 2, five times: 320 160 80 40 20 -> 20 x 20 = 400

--- Four distances become a box
box: 180, 298, 254, 368

--- Distribution focal loss: a side as 16 probabilities
expected value: 2 x 0.2 + 3 x 0.7 + 4 x 0.1 = 2.9 steps, times 16 = 46 pixels
weights 0.2 and 0.8, loss = 0.32 + 0.29 = 0.61
longest distance with 16 bins at stride 32: 15 x 32 = 480 pixels

--- Task-aligned assigner: score to the power of 0.5, times IoU to the power of 6
place A: score 0.9, IoU 0.6 -> 0.95 x 0.047 = 0.04
place B: score 0.5, IoU 0.9 -> 0.71 x 0.53 = 0.38
pause and try: score 0.64, IoU 1.0 -> 0.80    score 1.0, IoU 0.5 -> 0.016

--- ProgLoss: how the weights of the two heads change (245 rounds)
round   1: many answers 0.80   one answer 0.20
round  62: many answers 0.62   one answer 0.38
round 123: many answers 0.45   one answer 0.55
round 184: many answers 0.28   one answer 0.72
round 245: many answers 0.10   one answer 0.90

--- Small-target-aware assignment: a tiny object between the places
6 pixels wide: 0 columns inside, so 0 places
16 pixels wide: 2 columns inside, so 4 places

--- Quality on COCO, YOLO26n, from the paper of June 2026
many answers and clean-up 40.9, one answer 40.1: a difference of 0.8
```

### `structure.py`
```
     input     [3, 640, 640]
 0     Conv    [16, 320, 320]       464
 1     Conv    [32, 160, 160]     4,672
 2     C3k2    [64, 160, 160]     6,640
 3     Conv      [64, 80, 80]    36,992
 4     C3k2     [128, 80, 80]    26,080
 5     Conv     [128, 40, 40]   147,712
 6     C3k2     [128, 40, 40]    87,040
 7     Conv     [256, 20, 20]   295,424
 8     C3k2     [256, 20, 20]   346,112
 9     SPPF     [256, 20, 20]   164,608
10    C2PSA     [256, 20, 20]   249,728
11 Upsample     [256, 40, 40]         0
12   Concat     [384, 40, 40]         0
13     C3k2     [128, 40, 40]   119,808
14 Upsample     [128, 80, 80]         0
15   Concat     [256, 80, 80]         0
16     C3k2      [64, 80, 80]    34,304
17     Conv      [64, 40, 40]    36,992
18   Concat     [192, 40, 40]         0
19     C3k2     [128, 40, 40]    95,232
20     Conv     [128, 20, 20]   147,712
21   Concat     [384, 20, 20]         0
22     C3k2     [256, 20, 20]   463,104
23   Detect  reads blocks [16, 19, 22]     309,656

             backbone       neck       head   together
yolov8n     1,272,656    986,880    897,664  3,157,200
yolo11n     1,365,472    793,696    464,912  2,624,080
yolo26n     1,365,472    897,152    309,656  2,572,280

YOLO26n has two heads with 71,820 (box) + 83,008 (name) = 154,828 parameters each
with one head: 2,417,452
```

### `blocks.py`
```
two bottlenecks  [128, 40, 40] -> [128, 40, 40]   590,848 parameters
C2f              [128, 40, 40] -> [128, 40, 40]   197,632 parameters   same size as in the package: True
C3k2             [128, 40, 40] -> [128, 40, 40]   123,776 parameters   same size as in the package: True
SPPF             [128, 40, 40] -> [128, 40, 40]    41,344 parameters   same size as in the package: True
```

### `dfl.py`
```

car, place (216, 334), step 16 pixels, score 0.83
  left    bins 0 to 7 in percent:  0  0 74 25  0  0  0  0   -> 2.25 steps = 36 pixels
  top     bins 0 to 7 in percent:  0  0 74 26  0  0  0  0   -> 2.26 steps = 36 pixels
  right   bins 0 to 7 in percent:  0  0 63 37  0  0  0  0   -> 2.37 steps = 38 pixels
  bottom  bins 0 to 7 in percent:  0  3 87  9  0  0  0  0   -> 2.06 steps = 33 pixels

person, place (132, 258), step 8 pixels, score 0.36
  left    bins 0 to 7 in percent:  3  9 39 44  4  1  0  0   -> 2.39 steps = 19 pixels
  top     bins 0 to 7 in percent:  1 22 67 10  0  0  0  0   -> 1.86 steps = 15 pixels
  right   bins 0 to 7 in percent:  1 48 50  0  0  0  0  0   -> 1.50 steps = 12 pixels
  bottom  bins 0 to 7 in percent:  0  3 56 39  1  0  0  0   -> 2.40 steps = 19 pixels

loss for the example of the video: 0.61
same as in the package: True
```

### `assigner.py`
```
true box of the black car: [177, 298, 255, 364], places inside: 104
 1. place (232, 318) step 16   score 0.78   IoU 0.92   metric 0.55
 2. place (232, 334) step 16   score 0.81   IoU 0.91   metric 0.52
 3. place (216, 318) step 16   score 0.79   IoU 0.91   metric 0.52
 4. place (216, 350) step 16   score 0.83   IoU 0.91   metric 0.51
 5. place (200, 350) step 16   score 0.79   IoU 0.91   metric 0.51
 6. place (248, 334) step 16   score 0.72   IoU 0.92   metric 0.51
 7. place (216, 334) step 16   score 0.81   IoU 0.91   metric 0.50
 8. place (232, 350) step 16   score 0.80   IoU 0.91   metric 0.50
 9. place (200, 334) step 16   score 0.78   IoU 0.90   metric 0.49
10. place (200, 318) step 16   score 0.77   IoU 0.90   metric 0.46
all other 94 places together: the best of them has only 0.01
second head: place (216, 334), score 0.90, IoU 0.91, box [180, 298, 254, 368]
             distances in steps [2.27, 2.25, 2.38, 2.1], it is number 7 in the list of the first head
same ten places as in the package: True
```

### `two_heads.py`
```
street.jpg     first head:  199 boxes, after the clean-up  27   |   second head, no clean-up:  25
luggage.jpg    first head:   73 boxes, after the clean-up  10   |   second head, no clean-up:  10
zebras.jpg     first head:   26 boxes, after the clean-up   3   |   second head, no clean-up:   3
road.jpg       first head:   28 boxes, after the clean-up   5   |   second head, no clean-up:   5

COCO128: 519 objects
the favourite place of the second head is the best one of the first head: 14%, among the best ten: 99.6%
boxes for one object that was found: first head 8.7, second head 1.0
second head: no box 7%, one box 88%, two or more 5%
```

### `small_targets.py`
```
929 labelled objects
no place inside of the box:     12  (1.3%)
the same after the enlarging:    0
```

### `small_targets.py instances_val2017.json`
```
36,335 labelled objects
no place inside of the box:    513  (1.4%)
the same after the enlarging:    0
```

### `speed.py`
```
milliseconds (middle value of 15 runs), all boxes with a score above 0.001, as in a benchmark
photo           network  with NMS  without
road.jpg             61      1.11     0.41
zebras.jpg           59      1.14     0.25
luggage.jpg          58      1.49     0.29
street.jpg           71      2.14     0.35
```

### `nms_free.py`
```
answer: [5, 6] = objects x (four sides, score, name)
car            score 0.91   box [65, 287, 227, 375]
car            score 0.88   box [225, 262, 267, 294]
car            score 0.63   box [159, 257, 176, 271]
car            score 0.51   box [139, 261, 154, 268]
fire hydrant   score 0.28   box [79, 271, 85, 282]
```

### `nms_free.py dash.jpg`
Look at the two pick-up trucks: each of them has two boxes in the same place, one with the name car, and one with the name truck.
```
answer: [15, 6] = objects x (four sides, score, name)
car            score 0.88   box [0, 370, 326, 603]
car            score 0.74   box [959, 387, 1080, 425]
car            score 0.69   box [481, 336, 754, 585]
traffic light  score 0.65   box [9, 149, 40, 217]
traffic light  score 0.61   box [959, 249, 977, 287]
traffic light  score 0.59   box [1010, 229, 1029, 272]
traffic light  score 0.52   box [166, 145, 197, 209]
truck          score 0.51   box [750, 362, 944, 500]
car            score 0.48   box [283, 369, 459, 491]
traffic light  score 0.47   box [921, 265, 935, 297]
car            score 0.44   box [1093, 392, 1164, 664]
car            score 0.38   box [750, 362, 944, 500]
truck          score 0.32   box [283, 369, 459, 491]
traffic light  score 0.31   box [531, 310, 541, 333]
car            score 0.26   box [932, 392, 973, 421]
```

### `nms_free.py above.jpg`
Cars from straight above. The boxes are right, the names are wrong.
```
answer: [2, 6] = objects x (four sides, score, name)
cell phone     score 0.71   box [94, 49, 256, 351]
bus            score 0.57   box [315, 151, 489, 428]
```

### `nms_free.py aerial.jpg`
A city from an airplane, with dozens of parked cars. The network finds none of them: they are tiny, and it has never learned this view.
```
answer: [0, 6] = objects x (four sides, score, name)
```

### `video.py`
COCO has only 80 names, and most of these fruits are not in the list. So the network uses the nearest name that it knows.
```
second 14: first head  13 boxes | second head: nothing
second 15: first head  10 boxes | second head: orange 0.78
second 16: first head   0 boxes | second head: nothing
second 17: first head   7 boxes | second head: sports ball 0.56
second 18: first head  19 boxes | second head: apple 0.45, sports ball 0.72
second 19: first head  10 boxes | second head: apple 0.52
second 20: first head  13 boxes | second head: potted plant 0.26, vase 0.73
second 21: first head  10 boxes | second head: potted plant 0.34, vase 0.37
...
names: {'apple': 18, 'sports ball': 6, 'potted plant': 6, 'vase': 6, 'bird': 5, 'broccoli': 5, 'orange': 5, 'banana': 1}
```

## Papers and documentation
- J. Redmon and others, You Only Look Once, 2015
- C.-Y. Wang and others, CSPNet, 2019
- S. Liu and others, Path Aggregation Network, 2018
- A. Bochkovskiy and others, YOLOv4, 2020
- X. Li and others, Generalized Focal Loss, NeurIPS 2020
- C. Feng and others, TOOD: Task-aligned One-stage Object Detection, 2021
- Z. Ge and others, YOLOX, 2021
- A. Wang and others, YOLOv10: Real-Time End-to-End Object Detection, NeurIPS 2024
- G. Jocher and others, Ultralytics YOLO26, 2026, and the Ultralytics YOLO26 documentation
