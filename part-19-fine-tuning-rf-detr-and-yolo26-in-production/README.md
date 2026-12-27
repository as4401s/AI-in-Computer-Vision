# AI in Computer Vision 19: Fine-Tuning RF-DETR and YOLO26 in Production

Code for the nineteenth video of the course. How do you train a detector on your own photos, and prove that it works? We clean a real dataset of warehouse photos, train YOLO26 Nano and RF-DETR Nano on the same 300 photos, and test them with much more than one mark: mAP, small, medium and large objects, the six errors of TIDE, and calibration.

## What the video covers
Dataset curation (blurred photos, twins, data leakage, a locked warehouse), stratification, mosaic, mixup and perspective with Kornia, side-by-side training, COCO mAP 50 to 95 calculated by hand, recall for small, medium and large objects, TIDE error analysis, expected calibration error, temperature scaling and Platt scaling.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. Needs only NumPy. |
| `code/curate.py` | Looks for blurred photos and twins, shows what a random split would do, and divides the photos fairly. |
| `code/cow_leak.py` | Twins between training and test in a public drone dataset. |
| `code/get_photos.py` | Fetches the 800 photos of our split, and writes the labels for both training tools. |
| `code/augment.py` | Mosaic, mixup and perspective with Kornia. The boxes move with the photos. |
| `code/train_yolo.py` | Fine-tunes YOLO26 Nano. With the word `plain` it trains without augmentation. |
| `code/train_rfdetr.py` | Fine-tunes RF-DETR Nano. |
| `code/detect.py` | Asks the trained detectors about all photos of the validation and the two tests. |
| `code/measures.py` | Average precision and mAP in plain NumPy, compared with the official COCO program. |
| `code/tide.py` | The six errors of TIDE, and what each of them costs. |
| `code/calibration.py` | Calibration error, temperature, and the version with two numbers. |
| `code/report.py` | All results in one table. |
| `code/loco_tools.py` | Helpers: labels and photos of the dataset, overlap of boxes. |
| `data/split.json` | Our split: 300 photos for the training, 100 for the validation, 200 + 200 for the two tests. |
| `data/results/` | The answers of our trained detectors and all measured numbers. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
pip install "rfdetr[train]" pycocotools
python code/worked_examples.py
python code/calibration.py
python code/tide.py
python code/get_photos.py
python code/augment.py
python code/train_yolo.py
python code/train_rfdetr.py
python code/detect.py
python code/report.py
```

- `worked_examples.py`, `calibration.py` and `tide.py` work at once: the answers of our detectors are stored in `data/results`.
- `get_photos.py` reads only the photos that we need from the big zip file of the dataset (about 110 MB instead of 769 MB).
- The trainings run on a normal processor: YOLO26 about 3 minutes for one round (20 rounds), RF-DETR about 8 minutes (8 rounds). With a graphics card it is a matter of minutes.
- `curate.py` reads all 5,097 photos. Download the zip file first, and set the variable `LOCO_ZIP`. You don't need this step, because the result is stored in `data/split.json`.
- For your own photos: write your labels in the same way as `get_photos.py`, and change the names in `loco_tools.py`.

## Our results
Mean average precision 50 to 95, 200 test photos each. "Known" are photos of the same four warehouses as in the training. "New" is a warehouse that nobody trained with.

| Detector | Known | New | Known, overlap 50 % | New, overlap 50 % |
|---|---|---|---|---|
| YOLO26 Nano | 19.2 | 4.8 | 40.1 | 12.5 |
| RF-DETR Nano | 20.9 | 11.2 | 41.1 | 24.3 |
| YOLO26 Nano, without augmentation | 14.4 | 4.8 | 32.9 | 11.5 |

These numbers belong to very small trainings with 300 photos. Your numbers will be a little different, because the training contains some chance. And look at the photos, too: in the new warehouse, the blue boxes on the shelves have no labels, but in the other warehouses such boxes have labels. So a part of the difference comes from the labels.

## Licence of the networks
The code in this folder is our own. YOLO26 and the package ultralytics have the licence AGPL-3.0: if you use them in a product, read this licence first. RF-DETR Nano has the licence Apache 2.0. The trained weights are not stored in this repository.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
0. Augmentation: one pixel with mixup, and a box after the perspective
   0.5 x 200 + 0.5 x 100 = 150
   smallest and largest x: 95 and 200, smallest and largest y: 100 and 210
1. Average precision: 4 pallets, 5 answers
   the 1 surest: precision 1/1 = 1.00, recall 1/4 = 0.25
   the 2 surest: precision 2/2 = 1.00, recall 2/4 = 0.50
   the 3 surest: precision 2/3 = 0.67, recall 2/4 = 0.50
   the 4 surest: precision 3/4 = 0.75, recall 3/4 = 0.75
   the 5 surest: precision 3/5 = 0.60, recall 3/4 = 0.75
   by hand: 0.25 x 1 + 0.25 x 1 + 0.25 x 0.75 + 0.25 x 0 = 0.69, with 101 places: 0.69
2. mAP: the average over the limits, and then over the names
   three limits 0.60, 0.50, 0.10: 0.40
3. What does a mistake cost? The third answer is moved to the right place
   0.25 x 1 + 0.25 x 1 + 0.25 x 1 + 0.25 x 1 = 1.00, so the mistake has cost 0.31
4. Expected calibration error: 10 answers in two bins
   2 answers: sure 0.60, right 0.50, gap 0.10
   8 answers: sure 0.90, right 0.75, gap 0.15
   ECE = 0.8 x 0.15 + 0.2 x 0.10 = 0.14
5. The same answers with temperature 2
   0.90 -> 2.20 -> 1.10 -> 0.75
   0.60 -> 0.41 -> 0.20 -> 0.55
   ECE = 0.01
6. The last layer of RF-DETR for five names: 256 numbers go in, 6 come out
   6 x 256 + 6 = 1,542
7. 100 answers, all 90 percent sure, 70 are right
   ECE = 0.20
```

### `curate.py`
```
5,097 photos, 144 of them are too dark or blurred, and there are 387 pairs of twins
random split, 20 percent for the test: 92 of 1019 test photos have a twin in the training
after cleaning: 4,661 photos
           photos  warehouses              pallet  small load carrier            stillage        pallet truck            forklift
train         300  1+2+4+5                    279                  88                 103                 139                  38
val           100  1+2+4+5                     94                  24                  31                  44                  14
test_same     200  1+2+4+5                    185                  69                  58                  90                  27
test_new      200  3                          195                 106                  48                  50                  58
```

### `cow_leak.py`
```
Photos in the training: 1084  in the test: 299
Test photos with a training photo of the same video, at most 1 number away: 127
Test photos with a training photo of the same video, at most 3 numbers away: 145
```

### `calibration.py`
```
yolo26n: temperature 1.21, or factor 1.58 and shift 1.22
   test_same   8,215 answers, sure 0.304, right 0.432     ECE 0.128   with temperature 0.108   with two numbers 0.019
   test_new    6,679 answers, sure 0.242, right 0.301     ECE 0.061   with temperature 0.032   with two numbers 0.057
rfdetr: temperature 0.49, or factor 2.16 and shift 0.16
   test_same  17,045 answers, sure 0.288, right 0.208     ECE 0.118   with temperature 0.018   with two numbers 0.010
   test_new   18,429 answers, sure 0.272, right 0.151     ECE 0.127   with temperature 0.012   with two numbers 0.020
```

### `tide.py`
```
yolo26n  test_same  mAP 50 = 0.401     name 140 (+0.107)   place 5,678 (+0.136)   both 763 (+0.009)   twice 509 (+0.002)   background 8,927 (+0.030)   missed 1,636 (+0.104)
yolo26n  test_new   mAP 50 = 0.125     name 120 (+0.092)   place 6,333 (+0.148)   both 1,011 (+0.005)   twice 420 (+0.000)   background 9,410 (+0.045)   missed 1,886 (+0.070)
rfdetr   test_same  mAP 50 = 0.411     name 335 (+0.061)   place 6,035 (+0.154)   both 925 (+0.006)   twice 1,096 (+0.004)   background 8,058 (+0.024)   missed 1,727 (+0.107)
rfdetr   test_new   mAP 50 = 0.243     name 225 (+0.044)   place 6,552 (+0.143)   both 958 (+0.008)   twice 931 (+0.003)   background 8,551 (+0.045)   missed 1,659 (+0.096)
```

### `measures.py`
```
yolo26n  test_same  mAP 50 to 95: ours 0.1917, official 0.1917     mAP 50: ours 0.4012, official 0.4012
yolo26n  test_new   mAP 50 to 95: ours 0.0477, official 0.0477     mAP 50: ours 0.1253, official 0.1253
rfdetr   test_same  mAP 50 to 95: ours 0.2090, official 0.2090     mAP 50: ours 0.4110, official 0.4110
rfdetr   test_new   mAP 50 to 95: ours 0.1122, official 0.1122     mAP 50: ours 0.2430, official 0.2430
```

### `report.py`
```
YOLO26 Nano
   val        mAP 50 to 95: 0.200   mAP 50: 0.428   pallet 41   small load carrier 61   stillage 41   pallet truck 56   forklift 14
              found: small 30 %   medium 64 %   large 84 %      cost: name 0.099   place 0.150   both 0.005   twice 0.002   background 0.025   missed 0.109
              calibration error 0.137, with temperature 1.21: 0.118, with two numbers: 0.031
   test_same  mAP 50 to 95: 0.192   mAP 50: 0.401   pallet 42   small load carrier 41   stillage 56   pallet truck 50   forklift 12
              found: small 38 %   medium 61 %   large 81 %      cost: name 0.107   place 0.136   both 0.009   twice 0.002   background 0.030   missed 0.104
              calibration error 0.128, with temperature 1.21: 0.108, with two numbers: 0.019
   test_new   mAP 50 to 95: 0.048   mAP 50: 0.125   pallet 24   small load carrier 9   stillage 17   pallet truck 2   forklift 10
              found: small 18 %   medium 38 %   large 64 %      cost: name 0.092   place 0.148   both 0.005   twice 0.000   background 0.045   missed 0.070
              calibration error 0.061, with temperature 1.21: 0.032, with two numbers: 0.057
YOLO26 Nano, no augmentation
   val        mAP 50 to 95: 0.143   mAP 50: 0.340   pallet 33   small load carrier 55   stillage 27   pallet truck 31   forklift 25
              found: small 22 %   medium 57 %   large 76 %      cost: name 0.026   place 0.173   both 0.010   twice 0.001   background 0.039   missed 0.115
              calibration error 0.143, with temperature 1.40: 0.108, with two numbers: 0.024
   test_same  mAP 50 to 95: 0.144   mAP 50: 0.329   pallet 33   small load carrier 39   stillage 45   pallet truck 35   forklift 13
              found: small 31 %   medium 55 %   large 75 %      cost: name 0.070   place 0.158   both 0.009   twice 0.002   background 0.029   missed 0.108
              calibration error 0.140, with temperature 1.40: 0.107, with two numbers: 0.011
   test_new   mAP 50 to 95: 0.048   mAP 50: 0.115   pallet 17   small load carrier 7   stillage 15   pallet truck 3   forklift 16
              found: small 10 %   medium 30 %   large 56 %      cost: name 0.044   place 0.121   both 0.007   twice 0.000   background 0.034   missed 0.093
              calibration error 0.041, with temperature 1.40: 0.035, with two numbers: 0.078
RF-DETR Nano
   val        mAP 50 to 95: 0.192   mAP 50: 0.419   pallet 33   small load carrier 57   stillage 38   pallet truck 52   forklift 30
              found: small 20 %   medium 56 %   large 81 %      cost: name 0.030   place 0.171   both 0.006   twice 0.004   background 0.027   missed 0.095
              calibration error 0.119, with temperature 0.49: 0.013, with two numbers: 0.007
   test_same  mAP 50 to 95: 0.209   mAP 50: 0.411   pallet 34   small load carrier 43   stillage 54   pallet truck 54   forklift 20
              found: small 27 %   medium 56 %   large 82 %      cost: name 0.061   place 0.154   both 0.006   twice 0.004   background 0.024   missed 0.107
              calibration error 0.118, with temperature 0.49: 0.018, with two numbers: 0.010
   test_new   mAP 50 to 95: 0.112   mAP 50: 0.243   pallet 25   small load carrier 21   stillage 36   pallet truck 4   forklift 35
              found: small 10 %   medium 40 %   large 69 %      cost: name 0.044   place 0.143   both 0.008   twice 0.003   background 0.045   missed 0.096
              calibration error 0.127, with temperature 0.49: 0.012, with two numbers: 0.020
```

### `augment.py`
```
mosaic        14.9 ms for each photo on cpu, boxes [4, 23, 4] -> [4, 92, 4]
mixup          1.8 ms for each photo on cpu, boxes [4, 23, 4] -> [4, 46, 4]
perspective    8.0 ms for each photo on cpu, boxes [4, 23, 4] -> [4, 23, 4]
```

## Papers and documentation
- C. Mayershofer and others, LOCO: Logistics Objects in Context, ICMLA 2020
- A. Bochkovskiy and others, YOLOv4 (mosaic), 2020
- H. Zhang and others, mixup: Beyond Empirical Risk Minimization, ICLR 2018
- E. Riba and others, Kornia: an Open Source Differentiable Computer Vision Library for PyTorch, WACV 2020
- I. Robinson and others, RF-DETR: Neural Architecture Search for Real-Time Detection Transformers, 2025
- D. Bolya and others, TIDE: A General Toolbox for Identifying Object Detection Errors, ECCV 2020
- C. Guo and others, On Calibration of Modern Neural Networks, ICML 2017
- J. Platt, Probabilistic Outputs for Support Vector Machines, 1999
