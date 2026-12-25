# AI in Computer Vision 14: DINOv3 in Python, Dense Features, Correspondence and Probing

Code for the fourteenth video of the course. A large Vision Transformer writes 384 numbers for every small piece of a photo. We make these numbers visible, use them to find the same part on another animal, and read illnesses of plants and distances out of them. The large model is never trained.

## What the video covers
Dense patch features, principal component analysis (PCA) with numbers by hand, the first component as foreground, three components as red, green and blue, the blocks and the weights of DINOv3 ViT-S/16, what the different layers know, several layers together, zero-shot correspondence and keypoint transfer, cosine similarity, PCK, linear and attentive probes for classification and depth, and three examples: X-rays, photos from the air, and a robot that looks for the handle of a mug.

## The licence of DINOv3
The weights of DINOv3 have their own licence from Meta, the [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license). Whoever uses the weights accepts it, so please read it before the first run. Among other rules: if you pass the model on, the licence has to go with it, and if you publish results, you have to say that you used DINOv3. The weights are not stored in this repository. The scripts download them through the package timm.

If you do not want this licence, change `MODEL = "dinov3"` to `MODEL = "dinov2"` in `code/dense.py`. DINOv2 with registers has the same size and the licence Apache 2.0.

All results here and in the video were made with DINOv3 ViT-S/16. We ran the same scripts with DINOv2 ViT-S/14 too. Both cut the photo into the same number of patches. So DINOv3 gets a few more pixels (592 instead of 518), because its patches are larger:

| Test | DINOv2 small | DINOv3 small |
|---|---|---|
| Keypoints on people, last layer | 47.6 % | 50.4 % |
| Points on a desk, camera turned by 0 to 15 degrees | 60 % | 79 % |
| Points on a desk, 15 to 30 degrees | 38 % | 52 % |
| Points on a desk, 30 to 60 degrees | 26 % | 30 % |
| Ill leaves, linear probe | 91.7 % | 95.2 % |
| Ill leaves, attentive probe | 93.8 % | 96.7 % |
| Ill leaves, linear probe, only ten photos of each kind | 83.6 % | 81.2 % |
| Distance, linear probe, average error | 22.5 % | 22.2 % |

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
| `code/match_xray.py` | Medical example: one click on the tip of the heart, and the same place in five other X-rays, with layer 8 and with the last layer. |
| `code/match_robot.py` | Robot example: one click on the handle of a mug, the handle from seven other sides, and a test with 3,003 points. |
| `code/dinov3_transformers.py` | The same tokens with Hugging Face Transformers, after the documentation of the library. Not run by us. |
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
model: vit_small_patch16_dinov3.lvd1689m   21,586,944 weights, 12 blocks
photo in: (1, 3, 592, 592)
tokens out: (1, 1374, 384)  = 5 extra tokens (1 class, 4 registers) + 37 x 37 patches
last layer as a map: (37, 37, 384)
four layers together: (37, 37, 1536)
```

### `pca_colours.py`
```
8 photos, 10,952 patches, 384 numbers each
first component explains 11 % of all differences
  dog      animal:  23 % of the patches
  horse    animal:  19 % of the patches
  zebra    animal:  32 % of the patches
  cow      animal:  35 % of the patches
  sheep    animal:  24 % of the patches
  giraffe  animal:  26 % of the patches
  golden   animal:  25 % of the patches
  cat      animal:  44 % of the patches
on the animals, the top three components explain 14 %, 9 %, 7 % = 30 % together
written: data/pca_colours.jpg
```

### `match.py`
```
ear        horse (0.27, 0.24) 0.70  zebra (0.16, 0.09) 0.71  cow (0.93, 0.30) 0.62  sheep (0.63, 0.13) 0.63  giraffe (0.80, 0.11) 0.63  cat (0.45, 0.32) 0.70
nose       horse (0.18, 0.41) 0.69  zebra (0.19, 0.38) 0.64  cow (0.81, 0.47) 0.71  sheep (0.77, 0.28) 0.62  giraffe (0.83, 0.22) 0.66  cat (0.42, 0.41) 0.58
front paw  horse (0.70, 0.74) 0.70  zebra (0.54, 0.88) 0.69  cow (0.51, 0.87) 0.71  sheep (0.78, 0.94) 0.74  giraffe (0.44, 0.96) 0.61  cat (0.40, 0.67) 0.74
tail       horse (0.81, 0.51) 0.60  zebra (0.44, 0.64) 0.47  cow (0.09, 0.50) 0.72  sheep (0.43, 0.72) 0.51  giraffe (0.12, 0.66) 0.60  cat (0.04, 0.86) 0.61
back       horse (0.50, 0.52) 0.55  zebra (0.56, 0.47) 0.48  cow (0.23, 0.26) 0.62  sheep (0.50, 0.45) 0.60  giraffe (0.26, 0.50) 0.64  cat (0.56, 0.42) 0.61
written: data/match.jpg
```

### `match_people.py`
```
269 people, 807 pairs
layer 3                    right 22.9 %   left and right mixed up  7.8 %   of 9,902 keypoints
layer 6                    right 26.8 %   left and right mixed up  8.8 %   of 9,902 keypoints
layer 9                    right 38.2 %   left and right mixed up 11.2 %   of 9,902 keypoints
layer 11                   right 47.4 %   left and right mixed up 12.9 %   of 9,902 keypoints
layer 12, the last         right 50.4 %   left and right mixed up 15.5 %   of 9,902 keypoints
6, 9, 11 and 12 together   right 44.5 %   left and right mixed up 12.8 %   of 9,902 keypoints
the last layer, point by point: nose 78, left eye 81, right eye 79, left ear 73, right ear 68, left shoulder 50, right shoulder 49, left elbow 36, right elbow 42, left wrist 37, right wrist 42, left hip 45, right hip 43, left knee 37, right knee 36, left ankle 50, right ankle 46
for comparison, without looking, always the same place in the cut-out: 32.4 %
```

### `probe_leaves.py`
```
1,034 photos for training, 133 for validation, 128 for the test; (256, 384) per photo
linear probe     1,155 numbers to learn   validation 96.5 %   test 95.2 % (five runs, 92.2 to 97.7)
attentive probe  1,539 numbers to learn   validation 97.0 %   test 96.7 % (five runs, 96.1 to 96.9)
the half of the patches that counts more gets 88 % of the weight (without learning it would be 50 %)
linear probe with only ten photos per kind: test 81.2 %
```

### `probe_depth.py`
```
404 photos for learning, 184 photos of another room for the test, 1,024 patches per photo
always the same distance           average error 37.2 %   less than a quarter wrong: 41.0 %
only the place in the photo        average error 37.9 %   less than a quarter wrong: 37.4 %
linear probe, 385 numbers          average error 22.2 %   less than a quarter wrong: 52.7 %
attentive probe, 592,513 numbers   average error 22.5 %   less than a quarter wrong: 54.1 %
```

### `match_xray.py`
```
layer  8: (0.76, 0.72)  (0.72, 0.69)  (0.69, 0.66)  (0.85, 0.77)  (0.74, 0.72)
layer 12: (0.77, 0.74)  (0.72, 0.69)  (0.69, 0.66)  (0.82, 0.79)  (0.74, 0.74)
written: data/xray.jpg (first row layer 8, second row the last layer)
```

### `match_robot.py`
```
moment 150: the handle is at (0.14, 0.74), similarity 0.98
moment 146: the handle is at (0.29, 0.52), similarity 0.91
moment  10: the handle is at (0.52, 0.77), similarity 0.84
moment  14: the handle is at (0.45, 0.69), similarity 0.91
moment  18: the handle is at (0.13, 0.37), similarity 0.92
moment  20: the handle is at (0.18, 0.46), similarity 0.92
moment 136: the handle is at (0.64, 0.37), similarity 0.79
3,003 points, 155 photos. Right means: at most 24 of 480 pixels away
  camera turned by  0 to 15 degrees:  79 % right.   Only points that find their way back (86 %):  86 % right
  camera turned by 15 to 30 degrees:  52 % right.   Only points that find their way back (63 %):  66 % right
  camera turned by 30 to 60 degrees:  30 % right.   Only points that find their way back (47 %):  42 % right
  camera turned by 60 to 90 degrees:  16 % right.   Only points that find their way back (41 %):  22 % right
```

Some results are worth a second look:
- Before the second PCA, every animal loses its own average. Without this step, the first colour shows the kind of animal and not the part.
- The last layer is the best one for keypoints on people. In about 15 of 100 points, left and right get mixed up.
- The attentive probe is ahead of the linear probe by about two photos of 128. That is not much. It finds the whole leaf, not the single spots.
- For the distance, the large probe with attention is not better than the linear one (22.5 against 22.2 percent average error). It has 1,500 times more weights, and only 404 photos to learn from.
- In one of the photos of the desk (moment 136), the answer is wrong: the handle has turned to the front, and the model points to the side of the mug. The similarity is the lowest there.
- Points that find their way back to the click are right more often (86 instead of 79 percent for a small turn). That check needs no labels, but it does not make the points safe enough for a robot.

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
