# AI in Computer Vision 18: Detection Transformers, From DETR to RT-DETR and RF-DETR

Code for the eighteenth video of the course. Can a detector skip anchors and clean-up entirely, and just predict a set of objects? We match answers and objects with the Hungarian algorithm, follow one photo through DETR, look at its attention, and then run RT-DETR and RF-DETR.

## What the video covers
Detection as the prediction of a set, bipartite matching, the Hungarian algorithm step by step, the matching cost, the DETR architecture (ResNet-50, encoder, 100 object queries, decoder, two heads), why DETR needed 500 epochs, deformable attention, denoising training and DINO, the hybrid encoder and the query selection of RT-DETR, RF-DETR with its DINOv2 backbone, DEIMv2 with DINOv3, and tests on real photos with their mistakes.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand, with the Hungarian algorithm step by step. Needs only NumPy and SciPy. |
| `code/matcher.py` | The Hungarian matcher of DETR on a real photo with three bottles. |
| `code/detr_forward.py` | One photo through every part of DETR, with all shapes and parameters. |
| `code/attention.py` | Where an object query looks, before and after the training. |
| `code/queries.py` | The boxes after every decoder layer, and how many of the 100 queries find something. |
| `code/mini_detr.py` | A very small DETR that learns 120 photos: how often does the matching change? |
| `code/deformable.py` | Deformable attention in plain PyTorch, with the weights of the real network. |
| `code/denoise.py` | Wrong boxes that RT-DETR has to repair. |
| `code/rt_detr.py` | RT-DETR: parameters, starting places, and the boxes after every layer. |
| `code/rf_detr.py` | RF-DETR Nano: find objects, follow the shapes, measure the time. Also for your own photo. |
| `code/count_bottles.py` | How many equal things can DETR find? |
| `code/detr_tools.py` | Helpers: load DETR, prepare a photo, read the 100 answers. |
| `data/` | A photo with three bottles, and labels. The COCO photos are downloaded in the first run. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. No graphics card is needed. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/matcher.py
python code/detr_forward.py
python code/attention.py
python code/queries.py
python code/deformable.py
python code/denoise.py
python code/rt_detr.py
python code/rf_detr.py
python code/rf_detr.py my_photo.jpg
python code/count_bottles.py
python code/mini_detr.py 100
```

- `worked_examples.py` needs no download.
- The other scripts download trained networks once (160 to 350 MB each).
- `mini_detr.py` with all 400 rounds takes 15 to 30 minutes. With `100` at the end it stops after 100 rounds.
- The scripts read some inner parts of the package `transformers`. They were tested with version 5.27.1, and with `rfdetr` 1.14.1.

## Licence of the networks
The code in this folder is our own. The weights of DETR, Deformable DETR, RT-DETR and RF-DETR Nano have the licence Apache 2.0. Some other sizes of RF-DETR have a different licence, so read it before you use them. The weights are not stored in this repository.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
--- The party: how many metres does every guest walk to every chair?
[[1 2 6]
 [2 6 7]
 [5 4 3]]
shortest walk first: guest A takes chair 1, 1 m
shortest walk first: guest C takes chair 3, 3 m
shortest walk first: guest B takes chair 2, 6 m
together: 10 m
plan A1 B2 C3 = 10 m
plan A1 B3 C2 = 12 m
plan A2 B1 C3 = 7 m
plan A2 B3 C1 = 14 m
plan A3 B1 C2 = 12 m
plan A3 B2 C1 = 17 m
plans for 3 guests: 6, for 10 guests: 3,628,800

--- The Hungarian algorithm on this table
take the smallest number away in every row [1 2 3] 
 [[0 1 5]
 [0 4 5]
 [2 1 0]]
and in every column [0 1 0] 
 [[0 0 5]
 [0 3 5]
 [2 0 0]]
zeros: A2, B1, C3 -> 2 + 2 + 3 = 7 m

--- Pause and try: two guests, two chairs
A1 B2 = 10 m    A2 B1 = 5 m

--- From a photo to tokens (street, 800 x 1196 pixels)
25 x 38 = 950 tokens

--- Attention everywhere, or at a few points?
places on four maps: 19,947, pairs: 397,882,809
deformable: 8 heads x 4 points x 4 maps = 128 looks per place, together 2,553,216: 156 times less

--- RT-DETR: attention only on the coarse map
6,400 + 1,600 + 400 = 8,400 places, but only 400 of them talk to each other

--- RF-DETR Nano: 384 x 384 pixels in patches of 16 x 16
24 x 24 = 576 tokens, in 4 windows of 144
pixels compared with DETR: 6.5 times fewer

--- Training rounds (epochs)
DETR 500, Deformable DETR 50, DINO 12: 42 times fewer
```

### `matcher.py`
```
cost table: 100 answers x 3 objects
bottle 1 <- answer 67   name 1.00   distance 0.019   GIoU 0.90   cost -2.70
bottle 2 <- answer 71   name 0.99   distance 0.019   GIoU 0.86   cost -2.61
bottle 3 <- answer 98   name 0.99   distance 0.028   GIoU 0.84   cost -2.52
wrong line: answer 71 to bottle 1:   name 0.99   distance 0.360   GIoU -0.54   cost 1.90
Hungarian algorithm for 100 x 100: 0.17 ms
```

### `detr_forward.py`
```
photo         [1, 3, 800, 1196]
features      [1, 2048, 25, 38]
small          [1, 256, 25, 38]
tokens            [1, 950, 256]
queries              [100, 256]
out               [1, 100, 256]
names              [1, 100, 92]
boxes               [1, 100, 4]
same answer as the package: True

parameters
backbone ResNet-50   23,454,912
1 x 1 convolution       524,544
encoder, 6 layers     7,890,432
decoder, 6 layers     9,473,024
100 object queries       25,600
name head                23,644
box head                132,612
together             41,524,768
```

### `attention.py`
```
950 places in the street photo
before the training: 431 places get one half of the attention
after the training:  21 places get one half of the attention
```

### `queries.py`
```
luggage.jpg
   layer 1: 28 boxes, 15 of them have a double
   layer 2: 21 boxes, 11 of them have a double
   layer 3: 17 boxes,  2 of them have a double
   layer 4: 19 boxes,  2 of them have a double
   layer 5: 17 boxes,  4 of them have a double
   layer 6: 16 boxes,  2 of them have a double
street.jpg
   layer 1: 78 boxes, 17 of them have a double
   layer 2: 77 boxes, 15 of them have a double
   layer 3: 64 boxes,  8 of them have a double
   layer 4: 65 boxes,  4 of them have a double
   layer 5: 63 boxes,  2 of them have a double
   layer 6: 63 boxes,  6 of them have a double
zebras.jpg
   query 43: zebra 1.00
   query 12: zebra 0.98
   query 92: zebra 0.96
   query 27: zebra 0.81
   query 71: zebra 0.77
128 photos: on average, 9.2 of the 100 queries find an object
```

### `deformable.py`
```
four maps: [(100, 150), (50, 75), (25, 38), (13, 19)] together 19947 places
same numbers as the package: True
query 119: bus 0.85, box [92, 190, 225, 323], looks at 128 points
   (-113, 621)   weight 0.095
   (-144, -71)   weight 0.087
   (321, 658)   weight 0.070
   (144, 280)   weight 0.066
   (160, 290)   weight 0.060
```

### `denoise.py`
```
luggage.jpg  near  96 boxes: overlap before 0.39, after 0.87, score 0.86
luggage.jpg  far   96 boxes: overlap before 0.06, after 0.16, score 0.11
street.jpg   near  82 boxes: overlap before 0.37, after 0.82, score 0.84
street.jpg   far   82 boxes: overlap before 0.04, after 0.18, score 0.05
zebras.jpg   near 100 boxes: overlap before 0.38, after 0.86, score 0.86
zebras.jpg   far  100 boxes: overlap before 0.07, after 0.31, score 0.04
```

### `rt_detr.py`
```
backbone 23,474,016   hybrid encoder 11,950,848   decoder 7,226,296   together 42,891,372
street.jpg - starting places on the fine, middle and coarse map: [254, 0, 46]
   layer 1: 31 boxes, 0 doubles
   layer 2: 31 boxes, 0 doubles
   layer 3: 30 boxes, 0 doubles
   layer 4: 30 boxes, 0 doubles
   layer 5: 31 boxes, 0 doubles
   layer 6: 34 boxes, 0 doubles
luggage.jpg - starting places on the fine, middle and coarse map: [56, 0, 244]
   layer 1: 15 boxes, 0 doubles
   layer 2: 15 boxes, 0 doubles
   layer 3: 14 boxes, 0 doubles
   layer 4: 13 boxes, 0 doubles
   layer 5: 13 boxes, 0 doubles
   layer 6: 13 boxes, 0 doubles
```

### `rf_detr.py`
```
bottles.jpg: 3 objects
   bottle 0.96 [54, 108, 122, 312]
   bottle 0.95 [287, 109, 347, 313]
   bottle 0.94 [508, 107, 573, 315]
zebras.jpg: 3 objects
   zebra 0.92 [239, 119, 518, 398]
   zebra 0.74 [421, 79, 534, 394]
   zebra 0.7 [92, 106, 300, 411]
street.jpg: 24 objects
   bus 0.89 [95, 188, 225, 318]
   bus 0.89 [227, 134, 295, 220]
   bus 0.88 [572, 161, 640, 237]
   bus 0.87 [367, 119, 424, 196]
   car 0.87 [178, 299, 255, 368]

shapes
photo                           [1, 3, 384, 384]
patches of 16 x 16              [1, 576, 384]
in 4 windows, + 1 extra token   [4, 145, 384]
4 maps from the backbone        [1, 384, 24, 24]
projector: one map              [1, 256, 24, 24]
a score for every place         [1, 576, 91]
300 queries, decoder layer 1    [1, 300, 256]
300 queries, decoder layer 2    [1, 300, 256]
names                           [1, 300, 91]
boxes                           [1, 300, 4]

backbone 21,821,184   projector 1,444,864   the rest 7,201,250   together 30,467,298
of these, 936,000 belong to extra queries that only help in the training
one photo: 177 ms (different on every computer)
```

### `count_bottles.py`
```
  1 bottles: found [1, 1, 1], on average 1
  5 bottles: found [5, 5, 5], on average 5
 10 bottles: found [10, 10, 10], on average 10
 20 bottles: found [20, 20, 20], on average 20
 30 bottles: found [30, 30, 30], on average 30
 40 bottles: found [41, 40, 39], on average 40
 50 bottles: found [51, 48, 50], on average 50
 60 bottles: found [55, 56, 53], on average 55
 70 bottles: found [62, 66, 62], on average 63
 80 bottles: found [66, 67, 64], on average 66
 90 bottles: found [70, 71, 67], on average 69
100 bottles: found [75, 75, 75], on average 75
```

### `mini_detr.py`
```
120 photos with 730 objects
round   1: 100% of the objects got a new query,   0% are found
round   2:  21% of the objects got a new query,   0% are found
round   3:  24% of the objects got a new query,   0% are found
round  10:  19% of the objects got a new query,   0% are found
round  20:  27% of the objects got a new query,   1% are found
round  30:  28% of the objects got a new query,   4% are found
round  40:  29% of the objects got a new query,   5% are found
round  50:  27% of the objects got a new query,   9% are found
round  60:  28% of the objects got a new query,  11% are found
round  70:  24% of the objects got a new query,  18% are found
round  80:  21% of the objects got a new query,  26% are found
round  90:  25% of the objects got a new query,  24% are found
round 100:  22% of the objects got a new query,  32% are found
round 110:  19% of the objects got a new query,  35% are found
round 120:  15% of the objects got a new query,  40% are found
round 130:  11% of the objects got a new query,  42% are found
round 140:  14% of the objects got a new query,  41% are found
round 150:  11% of the objects got a new query,  44% are found
round 160:   9% of the objects got a new query,  52% are found
round 170:   8% of the objects got a new query,  52% are found
round 180:   8% of the objects got a new query,  50% are found
round 190:   7% of the objects got a new query,  56% are found
round 200:  10% of the objects got a new query,  57% are found
round 210:   8% of the objects got a new query,  56% are found
round 220:   9% of the objects got a new query,  56% are found
round 230:   9% of the objects got a new query,  58% are found
round 240:   7% of the objects got a new query,  56% are found
round 250:   6% of the objects got a new query,  58% are found
round 260:   4% of the objects got a new query,  59% are found
round 270:   7% of the objects got a new query,  62% are found
round 280:   6% of the objects got a new query,  62% are found
round 290:   4% of the objects got a new query,  65% are found
round 300:   5% of the objects got a new query,  67% are found
round 310:   4% of the objects got a new query,  66% are found
round 320:   4% of the objects got a new query,  71% are found
round 330:   5% of the objects got a new query,  63% are found
round 340:   3% of the objects got a new query,  62% are found
round 350:   4% of the objects got a new query,  70% are found
round 360:   3% of the objects got a new query,  69% are found
round 370:   5% of the objects got a new query,  72% are found
round 380:   4% of the objects got a new query,  71% are found
round 390:   4% of the objects got a new query,  72% are found
round 400:   3% of the objects got a new query,  76% are found
rounds 2 to 50: on average 27% of the objects change their query
after round 300: 4%
```

## Papers and documentation
- N. Carion and others, End-to-End Object Detection with Transformers (DETR), ECCV 2020
- H. W. Kuhn, The Hungarian method for the assignment problem, 1955
- X. Zhu and others, Deformable DETR, ICLR 2021
- F. Li and others, DN-DETR: Accelerate DETR Training by Introducing Query DeNoising, CVPR 2022
- H. Zhang and others, DINO: DETR with Improved DeNoising Anchor Boxes, ICLR 2023
- Y. Zhao and others, DETRs Beat YOLOs on Real-time Object Detection (RT-DETR), CVPR 2024
- I. Robinson and others, RF-DETR: Neural Architecture Search for Real-Time Detection Transformers, 2025
- S. Huang and others, Real-Time Object Detection Meets DINOv3 (DEIMv2), 2025
