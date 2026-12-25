# AI in Computer Vision 13: Self-Supervised Vision, From SimCLR and MAE to DINOv3

Code for the thirteenth video of the course. A small Vision Transformer learns to see from 20,000 photos without a single name, in three different ways: with pairs, with holes, and with a student and a teacher. Then we compare everything with the same test, and look at the large networks.

## What the video covers
Contrastive learning with the InfoNCE loss (SimCLR, MoCo v3), masked autoencoders, self-distillation with DINO, multi-crop, the slow teacher, collapse, centring and sharpening, Sinkhorn-Knopp, iBOT and KoLeo in DINOv2, Gram anchoring in DINOv3, and two examples: tissue under the microscope and photos from the air.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand: the contrastive loss, the masked patch, cross entropy, the slow teacher, centring, sharpening, Sinkhorn-Knopp, KoLeo, the Gram matrix. |
| `code/contrastive.py` | Family 1, pairs: two pieces of one photo belong together, all others are strangers (SimCLR, InfoNCE loss). |
| `code/masked.py` | Family 2, holes: hides 75 percent of the patches and paints them again (masked autoencoder). |
| `code/tiny_dino.py` | Family 3, student and teacher: multi-crop, slow teacher, centring, sharpening. You can switch off centring or sharpening and watch the collapse. Also holds Sinkhorn-Knopp and KoLeo in a few lines. |
| `code/compare.py` | The test: 20 nearest neighbours, for pixels, random weights, our three small networks, DINO and DINOv2. |
| `code/gram.py` | The Gram matrix, the Gram loss, and the friendships of one patch in a real photo. |
| `code/few_names.py` | Medical example: names only a few photos of tissue, and tests on new slides. Needs a file that `code/tissue.py` of part 12 makes. |
| `code/one_click.py` | Drone example: click on one tree, and find everything that looks like it. |
| `code/small_vit.py` | The small Vision Transformer with about one million weights that all three games use. |
| `code/load_stl10.py` | Loads the photos of STL-10. |
| `data/` | Two photos for the scripts. Downloads, trained weights and results land here too. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. No graphics card is needed. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/contrastive.py 30
python code/masked.py 30
python code/tiny_dino.py 30
python code/compare.py
python code/gram.py
python code/few_names.py
python code/one_click.py
```

- The photos: the first run streams STL-10 (2.6 GB) from the page of the authors, and keeps only what we need, about 900 MB. We use 20,000 of the 100,000 photos without names. The names of the other photos are only used for the test at the end.
- The number behind the three training scripts is the time in minutes. We trained for 30 minutes each. With 2 minutes you see that it works, but the network stays a beginner.
- `compare.py` needs the three trained networks. It also downloads DINO (85 MB) and DINOv2 (85 MB) through the package timm.

## Expected output
### `worked_examples.py`
```
1 million photos * 5 seconds = 1,389 hours = 174 days with 8 hours
1.689 billion photos * 5 seconds = 268 years without a break

divided by the temperature: [4. 1. 0.]   shares: 94 %  5 %  2 %
without dividing:           [0.8 0.2 0. ]   shares: 50 %  27 %  22 %
share of the partner 100 %: loss = -ln(1.00) = 0.00
share of the partner  94 %: loss = -ln(0.94) = 0.07
share of the partner  50 %: loss = -ln(0.50) = 0.69
batch of     4 photos:      8 pieces,      6 strangers
batch of   256 photos:    512 pieces,    510 strangers
batch of 8,192 photos: 16,384 pieces, 16,382 strangers
224 x 224 pixels, patches of 16 x 16: 196 patches, 49 are visible, 147 are hidden
96 x 96 pixels, patches of 8 x 8: 144 patches, 36 are visible, 108 are hidden

differences: [ 1  0 -2  0]   squared: [1 0 4 0]   mean: 1.25
cross entropy: 0.89   if the student says the same as the teacher: 0.80
slow average: 0.99 * 2 + 0.01 * 3 = 2.01   pause and try: 0.9 * 10 + 0.1 * 20 = 11

centring: [6 3 1] - [5 1 1] = [1 2 0]   the winner was answer 1 and is now answer 2
sharpening: shares without 24 %  67 %  9 %   with a temperature of one half 12 %  87 %  2 %
Sinkhorn, round 1: photo 1 63 %  37 %   photo 2 39 %  61 %   sum of the columns [1.02 0.98]
Sinkhorn, round 2: photo 1 62 %  38 %   photo 2 38 %  62 %   sum of the columns [1. 1.]
Sinkhorn, round 3: photo 1 62 %  38 %   photo 2 38 %  62 %   sum of the columns [1. 1.]
KoLeo: nearest neighbour at 1.0: loss 0.0
KoLeo: nearest neighbour at 0.5: loss 0.7
KoLeo: nearest neighbour at 0.1: loss 2.3

differences squared:
 [[0.   0.09 0.16]
 [0.09 0.   0.  ]
 [0.16 0.   0.  ]] 
added up: 0.5
```

### `contrastive.py`
```
19,968 photos,   1.4 minutes, loss 3.94
 39,936 photos,   2.7 minutes, loss 3.23
 59,904 photos,   4.2 minutes, loss 2.99
 79,872 photos,   5.7 minutes, loss 2.84
 99,840 photos,   7.0 minutes, loss 2.76
119,808 photos,   8.2 minutes, loss 2.68
  ...
419,328 photos,  26.5 minutes, loss 2.19
439,296 photos,  27.6 minutes, loss 2.18
459,264 photos,  28.7 minutes, loss 2.17
479,232 photos,  30.0 minutes, loss 2.17
480,000 photos,  30.0 minutes, loss 2.17
20 nearest neighbours: right for 47.2 % of 8,000 photos
```

### `masked.py`
```
encoder 1,016,448 weights, decoder 254,976 weights
   19,968 photos,   1.1 minutes, loss 0.872
   39,936 photos,   2.0 minutes, loss 0.546
   59,904 photos,   3.0 minutes, loss 0.490
   79,872 photos,   4.5 minutes, loss 0.462
   99,840 photos,   5.5 minutes, loss 0.447
  ...
  479,232 photos,  25.6 minutes, loss 0.333
  499,200 photos,  26.5 minutes, loss 0.332
  519,168 photos,  28.4 minutes, loss 0.332
  530,944 photos,  30.1 minutes, loss 0.332
saved data/masked.png
20 nearest neighbours: right for 38.7 % of 8,000 photos
```

### `tiny_dino.py`
```
step    25    0.3 minutes  loss  6.51  entropy of the teacher 5.60 (largest 6.93)  different answers 49
step    50    0.7 minutes  loss  5.58  entropy of the teacher 4.69 (largest 6.93)  different answers 25
step    75    1.3 minutes  loss  5.06  entropy of the teacher 4.28 (largest 6.93)  different answers 19
step   100    1.7 minutes  loss  5.55  entropy of the teacher 4.89 (largest 6.93)  different answers 20
step   125    2.1 minutes  loss  5.86  entropy of the teacher 5.18 (largest 6.93)  different answers 24
  ...
step  1850   28.4 minutes  loss  4.49  entropy of the teacher 2.85 (largest 6.93)  different answers 91
step  1875   28.9 minutes  loss  4.25  entropy of the teacher 2.65 (largest 6.93)  different answers 82
step  1900   29.3 minutes  loss  4.36  entropy of the teacher 2.75 (largest 6.93)  different answers 87
step  1925   29.7 minutes  loss  4.55  entropy of the teacher 2.99 (largest 6.93)  different answers 100
normal: 20 nearest neighbours, right for 35.9 % of 8,000 photos

# python code/tiny_dino.py 4 no-centring
step    25    0.4 minutes  loss  1.86  entropy of the teacher 1.21 (largest 6.93)  different answers 7
step    50    0.9 minutes  loss  0.50  entropy of the teacher 0.24 (largest 6.93)  different answers 3
step    75    1.3 minutes  loss  0.32  entropy of the teacher 0.16 (largest 6.93)  different answers 3
step   100    1.8 minutes  loss  0.18  entropy of the teacher 0.09 (largest 6.93)  different answers 2
step   125    2.2 minutes  loss  0.10  entropy of the teacher 0.05 (largest 6.93)  different answers 2
step   150    2.7 minutes  loss  0.11  entropy of the teacher 0.05 (largest 6.93)  different answers 2
step   175    3.1 minutes  loss  0.10  entropy of the teacher 0.05 (largest 6.93)  different answers 2
step   200    3.6 minutes  loss  0.12  entropy of the teacher 0.06 (largest 6.93)  different answers 3
no-centring: 20 nearest neighbours, right for 26.9 % of 8,000 photos

# python code/tiny_dino.py 4 no-sharpening
step    25    0.3 minutes  loss  7.21  entropy of the teacher 6.93 (largest 6.93)  different answers 44
step    50    0.7 minutes  loss  6.96  entropy of the teacher 6.93 (largest 6.93)  different answers 42
step    75    1.1 minutes  loss  6.93  entropy of the teacher 6.93 (largest 6.93)  different answers 36
step   100    1.7 minutes  loss  6.93  entropy of the teacher 6.93 (largest 6.93)  different answers 35
  ...
step   175    3.1 minutes  loss  6.93  entropy of the teacher 6.93 (largest 6.93)  different answers 70
step   200    3.6 minutes  loss  6.93  entropy of the teacher 6.93 (largest 6.93)  different answers 88
step   225    4.0 minutes  loss  6.93  entropy of the teacher 6.93 (largest 6.93)  different answers 93
no-sharpening: 20 nearest neighbours, right for 28.0 % of 8,000 photos
```

### `compare.py`
```
raw pixels                                right for 34.6 %
small ViT with random weights             right for 27.5 %
our masked autoencoder                    right for 38.7 %
our contrastive learning                  right for 47.2 %
our tiny DINO                             right for 35.9 %
DINO, small ViT, 1.3 million photos       right for 98.4 %
DINOv2, small ViT, 142 million photos     right for 99.1 %
```

### `gram.py`
```
old friendships minus new ones: [[0.0, -0.30000001192092896, 0.4000000059604645], [-0.30000001192092896, 0.0, 0.0], [0.4000000059604645, 0.0, 0.0]]
squared and added up: 0.50
1,369 patches, Gram matrix (1369, 1369) with 1,874,161 similarities
the chosen patch: most similar 0.96, least similar -0.08, half of all patches are below 0.04
saved data/friends.png
Gram loss after turning all tokens in the same way: 0.0000
Gram loss after adding noise to the tokens        : 16,033
```

### `few_names.py`
```
1 named photos of every kind (  8 names): right for 50.9 % of 5,000 photos on new slides (+- 2.8)
 2 named photos of every kind ( 16 names): right for 58.0 % of 5,000 photos on new slides (+- 3.4)
 5 named photos of every kind ( 40 names): right for 65.1 % of 5,000 photos on new slides (+- 2.2)
10 named photos of every kind ( 80 names): right for 68.9 % of 5,000 photos on new slides (+- 1.2)
20 named photos of every kind (160 names): right for 70.7 % of 5,000 photos on new slides (+- 1.5)
all named photos of nine slides, and one small layer: 80.9 % (see tissue.py in part 12)
```

### `one_click.py`
```
18 windows, 162 x 274 patches
tree   click at 0.72, 0.28: 13 % of the picture is similar
grass  click at 0.83, 0.45: 7 % of the picture is similar
road   click at 0.14, 0.42: 6 % of the picture is similar
```

Our three small networks saw 20,000 photos for 30 minutes. The real DINO saw more than one million photos for days, on large computers. So please don't use our numbers to say which of the three families is the best. Your own numbers will be a little different, because your computer manages more or fewer steps in 30 minutes.

## The formulas of this video
| Formula | In words |
|---|---|
| `loss = -log( exp(s_partner / T) / sum of exp(s_k / T) )` | InfoNCE: find your partner in the crowd |
| `loss = mean over hidden patches of (painted - real) ** 2` | masked autoencoder: only the holes count |
| `loss = -sum of P_teacher * log(P_student)` | DINO: say what your teacher says |
| `teacher = m * teacher + (1 - m) * student` | the teacher is a slow average of the student |
| `P_teacher = softmax((answers - centre) / T)` | centring and sharpening |
| `loss = -mean of log(distance to the nearest neighbour)` | KoLeo: keep your distance |
| `loss = sum of (X_S X_S^T - X_G X_G^T) ** 2` | Gram anchoring: keep the old friendships |

## The words of this video
| Word | Meaning |
|---|---|
| self-supervised learning | the picture gives the task, and the picture gives the answer |
| contrastive loss | two pieces of one photo come together, strangers go apart |
| masked autoencoder | hide most patches, and paint them again |
| self-distillation | a student learns from a teacher that is a slow copy of itself |
| multi-crop | the teacher sees large pieces, the student also small ones |
| collapse | the network gives the same answer for everything |
| Sinkhorn-Knopp | makes a table fair: every answer is used equally often |
| Gram matrix | how similar is every patch to every other patch? |

## Read more
- T. Chen, S. Kornblith, M. Norouzi and G. Hinton, "A Simple Framework for Contrastive Learning of Visual Representations", 2020
- X. Chen, S. Xie and K. He, "An Empirical Study of Training Self-Supervised Vision Transformers", 2021 (MoCo v3)
- M. Caron and others, "Emerging Properties in Self-Supervised Vision Transformers", 2021 (DINO)
- K. He and others, "Masked Autoencoders Are Scalable Vision Learners", 2021
- J. Zhou and others, "iBOT: Image BERT Pre-Training with Online Tokenizer", 2021
- M. Oquab and others, "DINOv2: Learning Robust Visual Features without Supervision", 2023
- O. Siméoni and others, "DINOv3", 2025
- R. Chen and others, "A General-Purpose Self-Supervised Model for Computational Pathology" (UNI), 2023

This is educational content on how technology works, not medical advice. `few_names.py` is an experiment for learning, not a medical product.
