# AI in Computer Vision 21: Image Segmentation, U-Net and Mask R-CNN to Mask2Former

Code for the twenty-first video of the course. We give a name to every single pixel of a photo. We build and train a small U-Net, compare semantic, instance and panoptic segmentation on the same street photo, look inside masked attention, and measure everything with the panoptic quality.

## What the video covers
Things and stuff, a name for one pixel, IoU with pixels, U-Net with its skip connections, transposed convolutions, a heavier loss in the gaps between cells, atrous convolutions and DeepLabV3+, Mask R-CNN and RoIAlign, panoptic segmentation, Mask2Former with masked attention, and the panoptic quality.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. Needs only NumPy. |
| `code/unet.py` | A small U-Net in PyTorch, and the shape of the maps after every step. |
| `code/cells.py` | The photos of cell nuclei: download, masks, gaps between nuclei, counting. |
| `code/train_unet.py` | Trains the U-Net three times: normal, without skip connections, and with heavy gaps. |
| `code/check_unet.py` | Tests the three networks on 50 new photos: overlap, counting, panoptic quality. |
| `code/street.py` | One street photo and three networks: DeepLabV3, Mask R-CNN and OneFormer. |
| `code/masked_attention.py` | Masked attention by hand, and one real query, layer after layer. |
| `code/panoptic_quality.py` | The panoptic quality in a few lines of NumPy. |
| `code/panoptic_coco.py` | EoMT in two sizes on 100 photos of COCO. |
| `data/results/` | The painted street photos and the stored answers. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/unet.py
python code/panoptic_quality.py
python code/train_unet.py
python code/check_unet.py
python code/street.py
python code/masked_attention.py
python code/panoptic_coco.py
```

- `worked_examples.py`, `unet.py` and `panoptic_quality.py` work at once.
- `train_unet.py` fetches 80 MB of microscope photos in the first run, and trains each network with 600 small steps. On two processor cores, that takes about ten minutes for each network. It must run before `check_unet.py`.
- `street.py` fetches about 550 MB of weights in the first run, `panoptic_coco.py` about 470 MB of weights, and only the 100 photos that we need.
- Everything runs on a normal processor.

## Licence of the networks
The code in this folder is our own. DeepLabV3 and Mask R-CNN come with torchvision (BSD-3-Clause). OneFormer and EoMT have the MIT License. The code of Mask2Former is free (MIT), but its finished weights are only for non-commercial use (CC BY-NC 4.0), so we do not use them. The weights are not stored in this repository.

## Expected output
Times are different on every computer, and a training gives slightly different numbers on another one.

### `worked_examples.py`
```
1. One pixel, three names: the largest certainty wins
   road    0.67
   car     0.09
   person  0.24
2. IoU of two outlines: 40 pixels are shared, 10 only in the answer, 10 only in the truth
   40 / (40 + 10 + 10) = 0.67
3. Max pooling forgets the place: two different squares, the same answer
   largest of [9, 1, 0, 2] = 9   largest of [1, 2, 0, 9] = 9
4. The short cut: 16 channels from below and 16 copied channels
   16 + 16 = 32 channels go into the next convolution
5. Atrous convolution: the same nine weights, but further apart
   rate  1:  3 x  3 pixels wide, 9 weights
   rate  6: 13 x 13 pixels wide, 9 weights
   rate 12: 25 x 25 pixels wide, 9 weights
   rate 18: 37 x 37 pixels wide, 9 weights
   seven numbers [0, 1, 2, 3, 4, 5, 6], weights [1, 2, 1], rate 2, in the middle: 1 + 6 + 5 = 12
6. RoIAlign: the box of the man begins at pixel 788, one place of a coarse map is 32 pixels wide
   788 / 32 = 24.6   rounded: 25   back in the photo: pixel 800, 12 pixels too far
   between the places 10 and 20, one quarter of the way: 0.75 x 10 + 0.25 x 20 = 12.5
7. A mask from a query: compare the query with two pixels
   pixel A: 2 x 1.5 - 1 x 0.5 =  2.5   sigmoid 0.92
   pixel B: 2 x 0.5 - 1 x 2.0 = -1.0   sigmoid 0.27
8. Masked attention: four places, and two of them are outside of the mask
   without the mask  [0.4  0.15 0.4  0.05]
   with the mask     [0.73 0.27 0.   0.  ]
9. Panoptic quality: three real people, three answers, two of them fit
   SQ = (0.9 + 0.7) / 2 = 0.80   RQ = 2 / (2 + 0.5 + 0.5) = 0.67   PQ = 0.53
10. Pause and try: four real cars, five answers, all four found with an overlap of 0.8
   SQ = 0.80   RQ = 4 / (4 + 0.5) = 0.89   PQ = 0.71
```

### `unet.py`
```
photo                       [1, 256, 256]
down.0                      [16, 256, 256]
down.1                      [32, 128, 128]
down.2                      [64, 64, 64]
floor                       [128, 32, 32]
up.0                        [64, 64, 64]
mix.0                       [64, 64, 64]
up.1                        [32, 128, 128]
mix.1                       [32, 128, 128]
up.2                        [16, 256, 256]
mix.2                       [16, 256, 256]
last                        [2, 256, 256]
482,466 parameters
with 64 channels on the first floor: 7,699,074
```

### `panoptic_quality.py`
```
right 2, extra 2, missed 2
SQ 0.875  x  RQ 0.500  =  PQ 0.438
```

### `check_unet.py`
```
50 photos, 5,638 real nuclei
normal         IoU 0.944   4,676 areas   SQ 0.922  RQ 0.861  PQ 0.794
no_short_cuts  IoU 0.937   4,844 areas   SQ 0.918  RQ 0.885  PQ 0.812
heavy_gaps     IoU 0.924   5,288 areas   SQ 0.919  RQ 0.940  PQ 0.864
```

### `street.py`
```
DeepLabV3, 4.5 seconds: one name for every pixel
   __background__    79.2 % of the photo, 7 areas
   car               17.7 % of the photo, 5 areas
   person             3.1 % of the photo, 1 areas
Mask R-CNN, 3.5 seconds: 30 things
   car 1.00, person 1.00, person 1.00, car 1.00, handbag 0.99, car 0.99, car 0.98, car 0.96, car 0.96, car 0.96, car 0.96, person 0.94, car 0.93, car 0.93, car 0.92, car 0.92, car 0.90, car 0.89, car 0.87, car 0.87, car 0.87, handbag 0.86, car 0.86, car 0.81, car 0.80, car 0.76, car 0.76, truck 0.75, car 0.72, car 0.71
OneFormer, 6.0 seconds: 25 parts, one for every pixel
   car 0.96, person 1.00, tree 1.00, car 0.97, car 0.99, car 1.00, car 0.98, road 0.96, car 0.92, person 1.00, car 0.68, signboard 0.93, car 0.99, car 0.84, street lamp 0.98, car 0.78, car 0.98, earth 0.90, building 0.98, car 0.86, bag 0.98, car 0.93, car 1.00, car 0.96, sky 1.00
   covered: 97.3 % of all pixels
```

### `masked_attention.py`
```
without a mask: [0.4  0.15 0.4  0.05]
with a mask:    [0.73 0.27 0.   0.  ]
woman: query 22, person. Overlap with the final mask, step 0 to 9:
   57 %  56 %  47 %  55 %  56 %  72 %  95 %  95 %  96 %  100 %
   attention on the thing, without the mask: 63 %  10 %  10 %  13 %  10 %  2 %  17 %  19 %  10 %
   attention on the thing, with the mask:    65 %  39 %  49 %  45 %  56 %  73 %  98 %  97 %  100 %
man: query 75, person. Overlap with the final mask, step 0 to 9:
   91 %  96 %  96 %  96 %  96 %  97 %  98 %  98 %  99 %  100 %
   attention on the thing, without the mask: 39 %  56 %  19 %  29 %  16 %  12 %  19 %  28 %  13 %
   attention on the thing, with the mask:    100 %  100 %  100 %  100 %  100 %  100 %  100 %  100 %  100 %
car: query 65, car. Overlap with the final mask, step 0 to 9:
   37 %  98 %  99 %  99 %  99 %  99 %  99 %  100 %  100 %  100 %
   attention on the thing, without the mask: 87 %  54 %  27 %  33 %  31 %  28 %  32 %  45 %  22 %
   attention on the thing, with the mask:    89 %  100 %  99 %  100 %  100 %  100 %  100 %  100 %  100 %
road: query 68, road. Overlap with the final mask, step 0 to 9:
   0 %  0 %  0 %  0 %  0 %  91 %  100 %  100 %  100 %  100 %
   attention on the thing, without the mask: 48 %  49 %  36 %  34 %  29 %  95 %  29 %  32 %  26 %
   attention on the thing, with the mask:    0 %  1 %  24 %  0 %  0 %  100 %  100 %  100 %  100 %
```

### `panoptic_coco.py`
```
EoMT small, 23,975,942 parameters, 100 photos
   all names  PQ 45.2   SQ 83.2   RQ 53.7   (124 names)
   things     PQ 53.5   SQ 82.8   RQ 63.7   (72 names)
   stuff      PQ 33.8   SQ 83.8   RQ 39.8   (52 names)
EoMT base, 93,663,110 parameters, 100 photos
   all names  PQ 51.1   SQ 82.9   RQ 60.8   (124 names)
   things     PQ 60.1   SQ 82.9   RQ 71.5   (72 names)
   stuff      PQ 38.5   SQ 82.8   RQ 46.0   (52 names)
```
These are only 100 photos. The official numbers use all 5,000 photos of COCO val2017.

## Papers
- O. Ronneberger, P. Fischer, T. Brox: *U-Net: Convolutional Networks for Biomedical Image Segmentation*, 2015, arXiv:1505.04597
- L.-C. Chen and others: *Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation* (DeepLabV3+), 2018, arXiv:1802.02611
- K. He, G. Gkioxari, P. Dollár, R. Girshick: *Mask R-CNN*, 2017, arXiv:1703.06870
- A. Kirillov and others: *Panoptic Segmentation*, 2018, arXiv:1801.00868
- B. Cheng and others: *Masked-attention Mask Transformer for Universal Image Segmentation* (Mask2Former), 2021, arXiv:2112.01527
- J. Jain and others: *OneFormer: One Transformer to Rule Universal Image Segmentation*, 2022, arXiv:2211.06220
- T. Kerssies and others: *Your ViT is Secretly an Image Segmentation Model* (EoMT), 2025, arXiv:2503.19108
