# AI in Computer Vision 14: DINOv3 in Python, Dense Features, Correspondence and Probing

Code for the fourteenth video of the course. A large Vision Transformer writes 384 numbers for every small piece of a photo. We make these numbers visible, use them to find the same part on another animal, and read illnesses of plants and distances out of them. The large model is never trained.

## What the video covers
Dense patch features, principal component analysis (PCA) with numbers by hand, the first component as foreground, three components as red, green and blue, the blocks and the weights of DINOv3 ViT-S/16, what the different layers know, several layers together, zero-shot correspondence and keypoint transfer, cosine similarity, PCK, linear and attentive probes for classification and depth, and three examples: X-rays, photos from the air, and a robot that looks for the handle of a mug.

## DINOv3 or DINOv2?
The weights of DINOv3 have their own licence. You have to read and accept it yourself, with your own account. All results here were made with the small model of DINOv2 with registers, which has the same size and the free licence Apache 2.0. The scripts are written for both: after you have accepted the licence, change `MODEL = "dinov2"` to `MODEL = "dinov3"` in `code/dense.py`. Your numbers will then be a little different from the ones below. We have not run this version.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand: PCA, the weights of the network, cosine similarity, PCK, the linear and the attentive probe, the distance from a logarithm. |
| `code/dense.py` | Opens the model, and takes out one token for every patch, from one or from several layers. |
| `code/pca_colours.py` | Turns the tokens of eight animals into colours. First component: animal or background. The next three: red, green, blue. |
| `code/match.py` | One click on the dog, and the same part on six other animals. Zero-shot keypoint transfer. |
| `code/match_people.py` | How often is a match right? 9,902 keypoints on 269 people, for five layers and for four layers together. |
| `code/probe_leaves.py` | Is the bean plant ill? A linear probe and an attentive probe on frozen tokens. |
| `code/probe_depth.py` | How far away is every patch? The same two kinds of probes, tested in another room. |
| `code/match_xray.py` | Medical example: one click on the tip of the heart, and the same place in five other X-rays. |
| `code/match_robot.py` | Robot example: one click on the handle of a mug, the handle from seven other sides, and a test with 3,003 points. |
| `code/dinov3_transformers.py` | The same tokens with DINOv3 and Hugging Face Transformers, after the documentation of the library. Not run by us, see above. |
| `code/desk.py` | Loads the photos of the desk, with distances and the places of the camera. |
| `data/` | Eight photos of animals. Downloads and results land here too. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. No graphics card is needed. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/dense.py
python code/pca_colours.py
python code/match.py
python code/match_people.py
python code/probe_leaves.py
python code/probe_depth.py
python code/match_xray.py
python code/match_robot.py
```

- The first run downloads the model (about 85 MB).
- `match_people.py` downloads 380 MB, `probe_leaves.py` 180 MB, `match_xray.py` 204 MB.
- `match_robot.py` streams one recording of 2 GB, and `probe_depth.py` four more, together 6 GB. They keep only about 600 MB. If you only want to see the idea, start with the other scripts.
- Your own photo: `python code/dense.py photo.jpg`
- In the video, a few long lines are shortened, so that you can read them. The calculation is the same.

## Expected output
### `worked_examples.py`
```
average of the four patches: [9. 7.]   length of the direction: 1.0
  sky   [-8. -6.] . [0.8 0.6] = -10.0
  grass [-4. -3.] . [0.8 0.6] =  -5.0
  leg   [4. 3.] . [0.8 0.6] =   5.0
  ear   [8. 6.] . [0.8 0.6] =  10.0
the best direction, found by numpy: [0.8 0.6]
pause and try: [13 10] gives 5.0

first layer: 16 * 16 * 3 * 384 + 384 = 295,296
one block: 1,774,080   twelve blocks: 21,288,960   together: 21.6 million
512 pixels, patches of 16: 1,024 patches + 1 class token + 4 registers = 1,029 tokens
518 pixels, patches of 14: 1,369 patches + 1 class token + 4 registers = 1,374 tokens
four layers together: 4 * 384 = 1,536 numbers per patch

ear of the dog and ear of the horse : 0.96
ear of the dog and belly            : 0.60
ear of the dog and grass            : 0.00
pause and try: patch 1 0.80   patch 2 0.60

a person of 300 pixels: close enough is less than 30 pixels. {12: True, 45: False}
scores for ill and healthy: [8 0]
weights of our leaf probe: 3 * 384 + 3 = 1,155
shares: [0.79 0.11 0.11]   simple average 3.3   weighted average 7.9
e^0.7 = 2.0 metres
```

### `dense.py`
```
model: vit_small_patch14_reg4_dinov2.lvd142m   22,057,344 weights, 12 blocks
photo in: (1, 3, 518, 518)
tokens out: (1, 1374, 384)  = 5 extra tokens (1 class, 4 registers) + 37 x 37 patches
last layer as a map: (37, 37, 384)
four layers together: (37, 37, 1536)
```

### `pca_colours.py`
```
8 photos, 10,952 patches, 384 numbers each
first component explains 10 % of all differences
  dog      animal:  32 % of the patches
  horse    animal:  26 % of the patches
  zebra    animal:  46 % of the patches
  cow      animal:  45 % of the patches
  sheep    animal:  36 % of the patches
  giraffe  animal:  45 % of the patches
  golden   animal:  43 % of the patches
  cat      animal:  39 % of the patches
on the animals, the top three components explain 11 %, 9 %, 8 % = 27 % together
written: data/pca_colours.jpg
```

### `match.py`
```
ear        horse (0.27, 0.22) 0.59  zebra (0.14, 0.08) 0.54  cow (0.94, 0.29) 0.36  sheep (0.61, 0.12) 0.44  giraffe (0.75, 0.12) 0.47  cat (0.36, 0.31) 0.58
nose       horse (0.18, 0.43) 0.54  zebra (0.18, 0.39) 0.46  cow (0.83, 0.50) 0.50  sheep (0.74, 0.27) 0.49  giraffe (0.85, 0.25) 0.51  cat (0.40, 0.41) 0.38
front paw  horse (0.39, 0.76) 0.52  zebra (0.53, 0.87) 0.63  cow (0.76, 0.86) 0.64  sheep (0.65, 0.94) 0.65  giraffe (0.44, 0.97) 0.51  cat (0.39, 0.69) 0.66
tail       horse (0.81, 0.58) 0.50  zebra (0.98, 0.34) 0.28  cow (0.08, 0.53) 0.54  sheep (0.40, 0.58) 0.40  giraffe (0.11, 0.58) 0.53  cat (0.04, 0.88) 0.45
back       horse (0.63, 0.39) 0.39  zebra (0.77, 0.34) 0.32  cow (0.20, 0.28) 0.54  sheep (0.42, 0.39) 0.48  giraffe (0.15, 0.50) 0.49  cat (0.18, 0.80) 0.53
written: data/match.jpg
```

### `match_people.py`
```
269 people, 807 pairs
layer 3                    right 22.4 %   left and right mixed up  6.6 %   of 9,902 keypoints
layer 6                    right 29.7 %   left and right mixed up  8.2 %   of 9,902 keypoints
layer 9                    right 40.0 %   left and right mixed up 11.1 %   of 9,902 keypoints
layer 11                   right 47.1 %   left and right mixed up 13.0 %   of 9,902 keypoints
layer 12, the last         right 47.6 %   left and right mixed up 14.2 %   of 9,902 keypoints
6, 9, 11 and 12 together   right 45.7 %   left and right mixed up 12.7 %   of 9,902 keypoints
the last layer, point by point: nose 80, left eye 82, right eye 81, left ear 72, right ear 71, left shoulder 43, right shoulder 46, left elbow 34, right elbow 41, left wrist 35, right wrist 39, left hip 37, right hip 36, left knee 33, right knee 36, left ankle 47, right ankle 44
for comparison, without looking, always the same place in the cut-out: 32.4 %
```

### `probe_leaves.py`
```
1,034 photos for training, 133 for validation, 128 for the test; (256, 384) per photo
linear probe     1,155 numbers to learn   validation 95.3 %   test 91.7 % (five runs, 89.8 to 94.5)
attentive probe  1,539 numbers to learn   validation 98.0 %   test 93.8 % (five runs, 93.0 to 94.5)
the ten most important of 256 patches get 33 % of the weight (without learning it would be 4 %)
linear probe with only ten photos per kind: test 83.6 %
```

### `probe_depth.py`
```
404 photos for learning, 184 photos of another room for the test, 1,024 patches per photo
always the same distance           average error 37.2 %   less than a quarter wrong: 41.0 %
only the place in the photo        average error 37.9 %   less than a quarter wrong: 37.4 %
linear probe, 385 numbers          average error 22.5 %   less than a quarter wrong: 57.5 %
attentive probe, 592,513 numbers   average error 23.2 %   less than a quarter wrong: 52.3 %
```

### `match_xray.py`
```
layer  8: (0.77, 0.69)  (0.72, 0.69)  (0.71, 0.64)  (0.85, 0.72)  (0.74, 0.74)
layer 12: (0.77, 0.69)  (0.72, 0.58)  (0.71, 0.63)  (0.85, 0.74)  (0.76, 0.69)
written: data/xray.jpg (first row layer 8, second row the last layer)
```

### `match_robot.py`
```
moment 150: the handle is at (0.14, 0.74), similarity 0.95
moment 146: the handle is at (0.29, 0.52), similarity 0.91
moment  10: the handle is at (0.53, 0.79), similarity 0.80
moment  14: the handle is at (0.44, 0.71), similarity 0.89
moment  18: the handle is at (0.13, 0.39), similarity 0.89
moment  20: the handle is at (0.17, 0.45), similarity 0.89
moment 136: the handle is at (0.69, 0.43), similarity 0.70
3,003 points, 155 photos. Right means: at most 24 of 480 pixels away
  camera turned by  0 to 15 degrees:  60 % right.   Only points that find their way back (70 %):  71 % right
  camera turned by 15 to 30 degrees:  38 % right.   Only points that find their way back (53 %):  50 % right
  camera turned by 30 to 60 degrees:  26 % right.   Only points that find their way back (44 %):  36 % right
  camera turned by 60 to 90 degrees:  15 % right.   Only points that find their way back (36 %):  20 % right
```

Four results are worth a second look:
- The last layer is the best one for keypoints on people. On X-rays, layer 8 fits a little better, because everybody stands in the same way and the place in the picture helps.
- The attentive probe is ahead of the linear probe by about three photos of 128. That is not much.
- For the distance, the large probe with attention is not better than the linear one. It has 1,500 times more weights, and only 404 photos to learn from.
- Points that find their way back to the click are right more often (71 instead of 60 percent for a small turn). That check needs no labels, but it does not make the points safe enough for a robot.

## The formulas of this video
| Formula | In words |
|---|---|
| `y = w * (x - m)` | PCA: subtract the average, then multiply with the direction |
| `similarity = A * B / (length of A * length of B)` | 1 means the same direction, 0 means nothing in common |
| `PCK = share of points with D < 0.1 * S` | close enough: less than one tenth of the size of the person |
| `scores = W * x + b` | linear probe: one row of weights for every answer |
| `a = softmax(x_i * q / root of d)`, then `sum of a_i * x_i` | attentive probe: important patches count more |
| `distance = e^(w * x + b)` | never negative, and ten percent too far counts the same near and far |

## The words of this video
| Word | Meaning |
|---|---|
| Dense feature | a list of numbers for every patch of a photo, not only one for the whole photo |
| PCA | principal component analysis: the directions in which the points differ the most |
| Correspondence | this place in one photo belongs to that place in another photo |
| Keypoint | a marked place, for example an ear or a knee |
| Zero-shot | without any training for this task |
| Backbone | the large trained model at the bottom |
| Frozen | its weights are not changed anymore |
| Probe | a tiny layer on top that shows what the frozen numbers already know |

## Sources
- O. Simeoni and others, DINOv3, 2025: https://arxiv.org/abs/2508.10104
- M. Oquab and others, DINOv2, 2023: https://arxiv.org/abs/2304.07193
- S. Amir and others, Deep ViT Features as Dense Visual Descriptors, 2021: https://arxiv.org/abs/2112.05814

This is educational content on how technology works, not medical advice.
