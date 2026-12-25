# AI in Computer Vision 15: Datasets, Labels, Metrics and Bias

Code for the fifteenth video of the course. How do you know a vision model is good, and good for whom? We build all important metrics from scratch, test a small X-ray network in an honest way, spoil labels on purpose, split by patient, and look behind the average.

## What the video covers
What is inside of a dataset, licences (ImageNet, COCO, Open Images, ADE20K, MedMNIST, TCIA, nuScenes, Waymo Open, VisDrone), annotation tools (CVAT, Label Studio), wrong labels and Cohen's kappa, class imbalance, training, validation and test set, data leakage, augmentation, accuracy, confusion matrix, precision, recall, F1, ROC curve and AUC, IoU, a first look at mean average precision, calibration and temperature scaling, dataset shift, subgroups, data sheets and model cards.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand: Cohen's kappa, accuracy, precision, recall, F1, IoU, average precision, calibration error. |
| `code/metrics.py` | All metrics from scratch: confusion matrix, precision, recall, F1, ROC and AUC, IoU, average precision, calibration error. Compared with scikit-learn, if it is installed. |
| `code/xray_report.py` | A small network looks for pneumonia, and we write an honest report: three thresholds, AUC, calibration, temperature scaling. |
| `code/label_noise.py` | What happens if 10, 20, 30 or 40 percent of the training labels are wrong? |
| `code/other_machine.py` | The same X-rays as if they came from another machine, with and without augmentation. |
| `code/detective.py` | Are the test photos different from the training photos? A small network tries to tell them apart. |
| `code/fair_split.py` | Split by patient, not by picture. And how large is the lie, if you split by picture? |
| `code/subgroups.py` | A trained detector finds people in 857 real photos. The average, and then every subgroup. |
| `code/model_card.py` | Writes a model card for the X-ray network from the real numbers. |
| `data/` | Downloads and results land here. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. No graphics card is needed. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/metrics.py
python code/xray_report.py
python code/label_noise.py
python code/other_machine.py
python code/detective.py
python code/fair_split.py
python code/subgroups.py
python code/model_card.py
```

- `xray_report.py` downloads 4 MB in the first run. `label_noise.py`, `other_machine.py` and `detective.py` use the same photos.
- `fair_split.py` needs a file that `code/tissue.py` of part 12 makes. Without it, it only shows the small example.
- `subgroups.py` downloads labels (241 MB), 857 photos (138 MB) and a trained network (74 MB), and needs about ten minutes.

## Expected output
### `worked_examples.py`
```
same answer 0.8, by luck 0.5, Cohen's kappa (0.8 - 0.5) / (1 - 0.5) = 0.6
always healthy: accuracy 99%, ill people found: 0
better model: accuracy 95.8%, recall 8 / 10 = 80%, precision 8 / 48 = 17%
F1 = 2 * 0.17 * 0.8 / (0.17 + 0.8) = 0.28, the simple mean would be 0.48
IoU: 8 / (16 + 16 - 8) = 8 / 24 = 0.33
after box 1: precision 1/1 = 1.00, recall 1/3 = 0.33
after box 2: precision 2/2 = 1.00, recall 2/3 = 0.67
after box 3: precision 2/3 = 0.67, recall 2/3 = 0.67
after box 4: precision 3/4 = 0.75, recall 3/3 = 1.00
after box 5: precision 3/5 = 0.60, recall 3/3 = 1.00
average precision 0.92
parcels: recall 15 / 20 = 75%, precision 15 / 25 = 60%
calibration error: 60 % * |0.9 - 0.8| + 40 % * |0.7 - 0.7| = 0.06, that is 6 points
```

### `metrics.py`
```
confusion matrix
 [[950  40]
 [  2   8]]
{'accuracy': 0.958, 'precision': 0.167, 'recall': 0.8, 'f1': 0.276}
a model that always says healthy: {'accuracy': 0.99, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}
IoU: 0.33
compared with scikit-learn: AUC 0.8160 and 0.8160, precision 0.7269 and 0.7269, recall 0.6908 and 0.6908, F1 0.7084 and 0.7084
```

### `xray_report.py`
```
training 4,708 photos: [1214 3494]   validation 524: [135 389]   test 624: [234 390]
a model that always says pneumonia is right for 62.5 % of the test
validation: right for 97.1 %   test: right for 85.1 %
threshold 0.50: [[141, 93], [0, 390]]  accuracy 85.1 %  precision 80.7 %  recall 100.0 %  f1 89.3 %
threshold 0.90: [[169, 65], [4, 386]]  accuracy 88.9 %  precision 85.6 %  recall 99.0 %  f1 91.8 %
threshold 0.99: [[186, 48], [15, 375]]  accuracy 89.9 %  precision 88.7 %  recall 96.2 %  f1 92.3 %
AUC of the test 0.954
as it is: mean confidence 97.0 %, right 85.1 %, calibration error 12.2 %
     13 answers with a confidence around  54 %: right  46 %
      5 answers with a confidence around  64 %: right  80 %
     17 answers with a confidence around  75 %: right  53 %
     29 answers with a confidence around  86 %: right  59 %
    560 answers with a confidence around 100 %: right  88 %
divided by T = 1.84: mean confidence 94.6 %, right 85.1 %, calibration error 9.8 %
     17 answers with a confidence around  54 %: right  59 %
     23 answers with a confidence around  65 %: right  57 %
     34 answers with a confidence around  75 %: right  56 %
     28 answers with a confidence around  85 %: right  61 %
    522 answers with a confidence around  99 %: right  90 %
```

### `label_noise.py`
```
0 % wrong labels: validation right 97.3 %   test right 83.2 %   (single trainings: 97.3, 96.9, 97.5)
 10 % wrong labels: validation right 94.6 %   test right 84.9 %   (single trainings: 95.6, 95.2, 92.9)
 20 % wrong labels: validation right 91.4 %   test right 86.5 %   (single trainings: 94.3, 91.6, 88.4)
 30 % wrong labels: validation right 86.3 %   test right 82.7 %   (single trainings: 89.7, 87.4, 81.9)
 40 % wrong labels: validation right 68.6 %   test right 68.2 %   (single trainings: 77.3, 75.8, 52.9)
```

### `other_machine.py`
```
without augmentation   with augmentation
the same machine           97.1 %                 97.1 %
brighter                   94.3 %                 96.9 %
darker                     95.6 %                 97.3 %
less contrast              90.8 %                 96.2 %
more noise                 93.9 %                 96.8 %
less sharp                 83.8 %                 94.7 %
```

### `detective.py`
```
training or validation?  healthy    AUC 0.47
training or validation?  pneumonia  AUC 0.52
training or test?        healthy    AUC 0.81
training or test?        pneumonia  AUC 0.61
```

### `fair_split.py`
```
patient of every photo: [1 1 1 2 2 3 3 3 3 4 5 5]
in the test?            [0 0 0 0 0 1 1 1 1 0 0 0]
split by photo: right for 94.0 % of 5,000 photos
split by slide: right for 80.9 % of 5,000 photos
```

### `subgroups.py`
```

857 photos, 1,870 people, 1,641 boxes with a score above 0.5
precision 77.3 %   recall 67.9 %   average precision 72.4 %
large people (more than 96 x 96 pixels)      473 people   found  95.6 %
middle                                       654 people   found  83.6 %
small people (less than 32 x 32 pixels)      743 people   found  36.3 %
1 to 3 people in the photo                   478 people   found  80.5 %
4 to 9 people                                581 people   found  65.7 %
10 or more people                            811 people   found  61.9 %
bright photos                              1,519 people   found  67.6 %
dark photos                                  351 people   found  68.9 %
dark photos, only large people               117 people   found  95.7 %
bright photos, only large people             356 people   found  95.5 %
```

### `model_card.py`
```
# Model card: small X-ray network

**What it is for:** learning how to test a model. A picture of 28 x 28 pixels goes in, the share of pneumonia comes out.
**What it is not for:** any decision about a real person.
**Training photos:** 4,708 chest X-rays of children, PneumoniaMNIST (CC BY 4.0). Three out of four show pneumonia.
**Test photos:** 624 X-rays from the official test set.

| Number | Test |
|---|---|
| Accuracy | 85.1 % |
| Recall (ill children found) | 100.0 % |
| Precision (alarms that are right) | 80.7 % |
| Healthy children with a false alarm | 93 of 234 |
| AUC | 0.95 |
| Calibration error | 12.2 points |

**Known weak points:** too many false alarms, and too sure of itself. On the validation photos, it looked much better than on the test.
**Not tested:** adults, other clinics, other machines. Age, sex and machine are not known for the photos, so no subgroup could be checked.
```

Three results are worth a second look:
- With 10 or 20 percent wrong labels, the network gets worse on the validation photos, but not on the test photos. The test photos are different from the training photos anyway, and a network that is trained with a few wrong labels is less sure of itself. With 40 percent wrong labels, it gets worse everywhere.
- In video 12, the careless test with the tissue gave 93.5 percent. There, we tested on one part of the photos. Here, every photo is tested once, and it is 94.0 percent. The honest number is 80.9 percent in both.
- Dark photos were not a problem for the detector. We expected something else. That is why you should measure, and not guess.

## The formulas of this video
| Formula | In words |
|---|---|
| `kappa = (agreement - luck) / (1 - luck)` | how much better than luck do two people agree? |
| `recall = TP / (TP + FN)` | did we find them all? |
| `precision = TP / (TP + FP)` | can I believe the alarm? |
| `F1 = 2 * precision * recall / (precision + recall)` | one number for both, close to the weaker one |
| `IoU = area of both / area together` | how good is a box? |
| `ECE = sum of share of the box * abs(sure - right)` | how far is the model away from being honest? |

## The words of this video
| Word | Meaning |
|---|---|
| label | the right answer, written down by a person |
| split | which photos are for learning, for choosing, and for the test |
| leakage | something from the test sneaks into the training |
| confusion matrix | a table: what is true, and what does the model say? |
| calibration | if a model says 90 percent sure, 90 percent should be right |
| dataset shift | the photos in real life are different from the photos in the training |
| subgroup | a part of the data, for example small people, or photos from one clinic |
| data sheet, model card | short documents that say what a dataset or a model is for, and what not |

## Read more
- T. Gebru and others, "Datasheets for Datasets", 2018
- M. Mitchell and others, "Model Cards for Model Reporting", 2018
- C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On Calibration of Modern Neural Networks", 2017
- C. G. Northcutt, A. Athalye and J. Mueller, "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks", 2021
- T. de Vries, I. Misra, C. Wang and L. van der Maaten, "Does Object Recognition Work for Everyone?", 2019
- T.-Y. Lin and others, "Microsoft COCO: Common Objects in Context", 2014
- J. Yang and others, "MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification", 2021

This is educational content on how technology works, not medical advice. `xray_report.py` is an experiment for learning on tiny pictures, not a medical product.
