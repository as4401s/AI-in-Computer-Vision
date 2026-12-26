# AI in Computer Vision 16: Object Detection Evolution and Geometric Losses

Code for the sixteenth video of the course. How does a computer draw a box around every car in a crowded street, and decide which boxes are duplicates? We look inside of three well-known detectors, build the box losses and non-maximum suppression from scratch, and see where they fail.

## What the video covers
Bounding boxes, from R-CNN to Faster R-CNN, two stages and one stage, anchors, IoU, matching, Faster R-CNN with its feature pyramid, region proposal network and box head, RetinaNet, FCOS without anchors, the imbalance between background and objects, cross-entropy, focal loss, varifocal loss, L1 loss, IoU, GIoU, DIoU and CIoU loss, greedy non-maximum suppression, crowds, Soft-NMS, latency spikes on small devices, and three tests: a sorting hall, a view from above and a self-driving car.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. Needs only NumPy. |
| `code/box_losses.py` | IoU, GIoU, DIoU and CIoU in NumPy and in PyTorch, compared with torchvision. Then a race with 171,500 wrong boxes: which loss brings them to the right place? |
| `code/nms.py` | Greedy non-maximum suppression in NumPy and in PyTorch, compared with torchvision. And Soft-NMS. |
| `code/focal_loss.py` | The focal loss in five lines, compared with torchvision. |
| `code/shapes.py` | The shapes of the feature pyramid of Faster R-CNN, and its parameters. |
| `code/detectors.py` | Loads the three trained detectors. Run alone, it prints the shapes and the parameters of every block. |
| `code/one_photo.py` | From all the guesses to a few boxes, for one photo and three detectors. Also for your own photo. |
| `code/imbalance.py` | How many anchors belong to an object, how many are background, and what focal loss does about it. |
| `code/crowd.py` | Where non-maximum suppression fails: suitcases and zebras that stand close together. |
| `code/latency.py` | Why the clean-up takes a different time for every photo. |
| `data/` | One photo from above, and the labels of four COCO photos. The photos are downloaded in the first run. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. No graphics card is needed. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/box_losses.py
python code/nms.py
python code/focal_loss.py
python code/shapes.py
python code/detectors.py
python code/one_photo.py
python code/imbalance.py
python code/crowd.py
python code/latency.py
python code/one_photo.py my_photo.jpg
```

- `worked_examples.py`, `box_losses.py`, `nms.py` and `focal_loss.py` need no download.
- The other scripts download the trained networks once, 430 MB together (torchvision, BSD 3-Clause).
- `imbalance.py` and `crowd.py` also accept the COCO label file: `python code/imbalance.py instances_val2017.json`. You find it in `annotations_trainval2017.zip` on the COCO website. Without it, they only do the first part.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
--- IoU: how well do two boxes fit?
IoU = 15 / 33 = 0.45
pause and try: 12 / 20 = 0.60

--- How many anchors? (photo 800 x 1216 pixels inside of RetinaNet)
P3: one step is   8 pixels, 100 x 152 = 15,200 places
P4: one step is  16 pixels,  50 x  76 =  3,800 places
P5: one step is  32 pixels,  25 x  38 =    950 places
P6: one step is  64 pixels,  13 x  19 =    247 places
P7: one step is 128 pixels,   7 x  10 =     70 places
all places 20,267, times 9 anchors = 182,403

--- How a network writes a box: four small numbers for one anchor
centre (108, 90), width 98, height 40

--- Parameters, counted by hand
RPN, one 3 x 3 convolution, 256 to 256:  256 x 256 x 9 + 256 = 590,080
box head, first dense layer:  256 x 7 x 7 x 1,024 + 1,024 = 12,846,080
RetinaNet, last layer for the names:  256 x 9 x (9 x 91) + 819 = 1,887,795

--- Many easy boxes against a few hard ones (cross-entropy)
100,000 easy boxes, right answer with 99 %: 100000 x 0.0101 = 1,005
100 hard boxes, right answer with 10 %: 100 x 2.30 = 230

--- The same with focal loss
easy: 100000 x 0.0000010 = 0.10
hard: 100 x 1.865 = 187
right answer with 90%: factor (1 - 0.9) squared = 0.0100, cross-entropy 0.105, focal loss 0.0011
right answer with 99%: factor (1 - 0.99) squared = 0.0001, cross-entropy 0.010, focal loss 0.0000
right answer with 50%: factor (1 - 0.5) squared = 0.2500, cross-entropy 0.693, focal loss 0.1733
right answer with 10%: factor (1 - 0.1) squared = 0.8100, cross-entropy 2.303, focal loss 1.8651

--- Varifocal loss: the target is the IoU
object, IoU 0.8, score 0.5: 0.8 x 0.693 = 0.555
background, score 0.1: 0.75 x 0.1 squared x 0.105 = 0.000790

--- Four box losses for two boxes that don't touch
IoU = 0 / 8 = 0, so the IoU loss is 1
frame around both: 12, empty part 4, GIoU = 0 - 4 / 12 = -0.33, loss 1.33
IoU = 0 / 8 = 0, so the IoU loss is 1
frame around both: 24, empty part 16, GIoU = 0 - 16 / 24 = -0.67, loss 1.67
centres: 16, diagonal: 40, DIoU = 0 - 16 / 40 = -0.40, loss 1.40
CIoU, box 40 x 20 against 20 x 40, same centre:
  IoU 0.33, v = 0.168, alpha = 0.201, CIoU = 0.300, loss 0.70

--- The same L1 error, but a different fit
near bus, 200 x 200 pixels: L1 error 40, IoU 36100 / 43900 = 0.82
far car, 20 x 20 pixels: L1 error 40, IoU 100 / 700 = 0.14

--- Non-maximum suppression by hand
A against B: IoU 0.75 -> cross it out
A against C: IoU 0.00 -> stays
A against D: IoU 0.86 -> cross it out
A against E: IoU 0.00 -> stays
C against E: IoU 0.68 -> cross it out
kept: ['A', 'C']

--- Soft-NMS: the score goes down instead
score 0.80, IoU 0.3: 0.80 x exp(-0.3 x 0.3 / 0.5) = 0.67
score 0.80, IoU 0.6: 0.80 x exp(-0.6 x 0.6 / 0.5) = 0.39
score 0.80, IoU 0.8: 0.80 x exp(-0.8 x 0.8 / 0.5) = 0.22
```

### `box_losses.py`
```
GIoU: PyTorch against torchvision 0.000001, NumPy against torchvision 0.000001
DIoU: PyTorch against torchvision 0.000000, NumPy against torchvision 0.000000
CIoU: PyTorch against torchvision 0.000000, NumPy against torchvision 0.000000

171,500 wrong boxes, 141,312 of them don't touch the right box
loss   mean IoU after    10     50    100    200 steps | well placed (IoU above 0.9) | of those that didn't touch
L1                    0.53   0.76   0.76   1.00       | 100.0 %                     | 100.0 %
IoU                   0.06   0.12   0.13   0.18       |  17.6 %                     |   0.0 %
GIoU                  0.10   0.35   0.48   0.77       |  64.8 %                     |  57.3 %
DIoU                  0.08   0.27   0.45   0.78       |  68.7 %                     |  62.0 %
CIoU                  0.08   0.28   0.47   0.82       |  72.8 %                     |  67.0 %
```

### `nms.py`
```
2,000 boxes, kept: 113 | same as torchvision: True | NumPy the same: True

boxes     time on one processor core
   100        0.03 ms, 20 kept
 1,000        0.61 ms, 145 kept
10,000       41.36 ms, 1,089 kept
50,000      532.25 ms, 3,037 kept
```

### `focal_loss.py`
```
background right with  99%   loss 0.000001
background right with  90%   loss 0.000784
object     right with  90%   loss 0.000261
object     right with  10%   loss 0.467038
same as torchvision: True
```

### `shapes.py`
```
P2 [256, 200, 304]
P3 [256, 100, 152]
P4 [256, 50, 76]
P5 [256, 25, 38]
P6 [256, 13, 19]
41,755,286 parameters
```

### `detectors.py`
```
photo [3, 428, 640]

Faster R-CNN: 41,755,286 parameters
  resized photo with a border: [3, 800, 1216]
  ResNet-50, output 2: [256, 200, 304]
  ResNet-50, output 3: [512, 100, 152]
  ResNet-50, output 4: [1024, 50, 76]
  ResNet-50, output 5: [2048, 25, 38]
  pyramid: P2 [256, 200, 304], P3 [256, 100, 152], P4 [256, 50, 76], P5 [256, 25, 38], P6 [256, 13, 19]
  parameters: ResNet-50 23,454,912, pyramid 3,344,384
  region proposal network 593,935, box head 14,362,055
  places 80,997, anchors 242,991

RetinaNet: 34,014,999 parameters
  resized photo with a border: [3, 800, 1216]
  ResNet-50, output 3: [512, 100, 152]
  ResNet-50, output 4: [1024, 50, 76]
  ResNet-50, output 5: [2048, 25, 38]
  pyramid: P3 [256, 100, 152], P4 [256, 50, 76], P5 [256, 25, 38], P6 [256, 13, 19], P7 [256, 7, 10]
  parameters: ResNet-50 23,454,912, pyramid 3,868,672
  part for the names 4,248,115, part for the boxes 2,443,300
  places 20,267, guesses 182,403

FCOS: 32,269,600 parameters
  resized photo with a border: [3, 800, 1216]
  ResNet-50, output 3: [512, 100, 152]
  ResNet-50, output 4: [1024, 50, 76]
  ResNet-50, output 5: [2048, 25, 38]
  pyramid: P3 [256, 100, 152], P4 [256, 50, 76], P5 [256, 25, 38], P6 [256, 13, 19], P7 [256, 7, 10]
  parameters: ResNet-50 23,454,912, pyramid 3,868,672
  part for the names 2,572,123, part for the boxes 2,373,893
  places 20,267, guesses 20,267
```

### `one_photo.py`
```
Faster R-CNN: 791 boxes with a score above 0.05, 137 after non-maximum suppression, 53 with a score above 0.5
  20 car, 17 person, 11 bus, 3 bicycle, 1 truck, 1 horse | network 3.4 s, clean-up 6 ms
RetinaNet: 18,854 boxes with a score above 0.05, 1372 after non-maximum suppression, 33 with a score above 0.5
  18 car, 7 bus, 6 person, 1 truck, 1 bicycle | network 2.1 s, clean-up 82 ms
FCOS: 214,586 boxes with a score above 0.05, 38778 after non-maximum suppression, 40 with a score above 0.5
  21 car, 9 bus, 7 person, 2 truck, 1 bicycle | network 5.1 s, clean-up 2928 ms
```

### `imbalance.py instances_val2017.json`
```
street.jpg: 41 objects, 182,403 anchors, 1055 belong to an object, 179,223 are background, 1 to 170
  cross-entropy  objects   1788.17, background  16012.95, of this easy background  13415.38 = 75.4 % of everything
  focal loss     objects    142.35, background     44.26, of this easy background      2.43 =  1.3 % of everything
road.jpg: 7 objects, 163,206 anchors, 117 belong to an object, 162,883 are background, 1 to 1,392
  cross-entropy  objects    131.02, background   4829.11, of this easy background   4486.51 = 90.5 % of everything
  focal loss     objects      8.42, background      4.34, of this easy background      0.31 =  2.5 % of everything

4,952 photos of COCO: 169,871 anchors per photo, 166 belong to an object
background to object: middle photo 1,551 to 1, more than 10,000 to 1 in 2 % of the photos
```

### `crowd.py instances_val2017.json`
```
luggage.jpg: 12 times suitcase in the labels, largest overlap of two of them: IoU 0.31
  426 boxes before the clean-up, 149 of them with a score above 0.5
  threshold 0.3: 12 boxes, objects found and boxes too many: (10, 2)
  threshold 0.5: 13 boxes, objects found and boxes too many: (10, 3)
  threshold 0.7: 20 boxes, objects found and boxes too many: (10, 10)
  thresholds from 0.01 to 0.99 with one box for every object, and none left over: 0
  Soft-NMS     : 12 boxes, objects found and boxes too many: (10, 2)
zebras.jpg: 4 times zebra in the labels, largest overlap of two of them: IoU 0.47
  199 boxes before the clean-up, 95 of them with a score above 0.4
  threshold 0.3:  2 boxes, objects found and boxes too many: (2, 0)
  threshold 0.5:  3 boxes, objects found and boxes too many: (3, 0)
  threshold 0.7:  7 boxes, objects found and boxes too many: (4, 3)
  thresholds from 0.01 to 0.99 with one box for every object, and none left over: 0
  Soft-NMS     :  4 boxes, objects found and boxes too many: (4, 0)

COCO, 36,334 real objects. A perfect detector with NMS at 0.5 loses 197 of them, 0.5 %.
In groups of 10 and more: 69 of 9,676, 0.7 %
  hot dog      5 of 125, 4.0 %
  baseball bat 4 of 145, 2.8 %
  zebra        7 of 266, 2.6 %
  book         29 of 1,129, 2.6 %
  motorcycle   8 of 367, 2.2 %
  knife        7 of 325, 2.2 %
  fork         4 of 215, 1.9 %
```

### `latency.py`
```
road.jpg     network  1.6 s,  2,162 boxes go into the clean-up, it needs    1.23 ms and keeps 276
zebras.jpg   network  1.9 s,    724 boxes go into the clean-up, it needs    0.11 ms and keeps 31
luggage.jpg  network  6.5 s,  6,891 boxes go into the clean-up, it needs    4.54 ms and keeps 371
street.jpg   network  7.8 s, 18,854 boxes go into the clean-up, it needs   13.72 ms and keeps 1,372
```

### `one_photo.py above.jpg`
Cars from straight above. The networks have learned from photos that were taken from the side, so the names are often wrong.
```
Faster R-CNN: 131 boxes with a score above 0.05, 9 after non-maximum suppression, 2 with a score above 0.5
  1 cell phone, 1 car | network 5.9 s, clean-up 1 ms
RetinaNet: 793 boxes with a score above 0.05, 33 after non-maximum suppression, 2 with a score above 0.5
  1 cell phone, 1 car | network 5.6 s, clean-up 2 ms
FCOS: 19,187 boxes with a score above 0.05, 3460 after non-maximum suppression, 2 with a score above 0.5
  2 cell phone | network 1.7 s, clean-up 152 ms
```

## Papers
- S. Ren and others, Faster R-CNN, 2015
- T.-Y. Lin and others, Focal Loss for Dense Object Detection, 2017 (RetinaNet)
- N. Bodla and others, Soft-NMS, 2017
- Z. Tian and others, FCOS: Fully Convolutional One-Stage Object Detection, 2019
- H. Rezatofighi and others, Generalized Intersection over Union, 2019
- Z. Zheng and others, Distance-IoU Loss, 2020 (DIoU and CIoU)
- H. Zhang and others, VarifocalNet, 2021
