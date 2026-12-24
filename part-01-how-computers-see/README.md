# AI in Computer Vision 1: How Computers See

Code for the first video of the course. Every number on the screen comes from these files, so you can repeat it, change it, and see what happens.

## What the video covers
What a picture is for a computer (pixel, channel, tensor), what happens inside a model that reads it (window, weights, feature map, parameters, attention), how to read the answers (percentages, boxes, IoU, masks), how a model can go wrong (a shortcut, and a new place), and where all of this is used: in hospitals, in warehouses, in cars, on robots and on drones.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Repeats every small calculation of the video: picture size, one window over a photo, percentages from scores, box overlap. |
| `code/formulas_in_code.py` | Every formula of the video in a few lines of NumPy: convolution, softmax, the loss, one parameter that walks downhill, attention, and intersection over union. |
| `code/networks.py` | Builds the small network and counts the Vision Transformer ViT-B/16, with the shape after every block. |
| `code/train_small_network.py` | Trains the small network on handwritten digits. With `--shortcut`, every digit gets its own paper colour, and you can watch the network take the shortcut. |
| `code/pixels_to_decision.py` | An extra: takes your own picture from pixels to a tensor, and through a trained network to five labels. |
| `data/cat.png`, `data/digits.npz` | The cat photo and 10,000 small pictures of handwritten digits. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/formulas_in_code.py
python code/networks.py
python code/train_small_network.py
python code/train_small_network.py --shortcut
python code/pixels_to_decision.py my_picture.jpg
```

Try this: change one weight of the window in `worked_examples.py`, or the paper colours in `train_small_network.py`, and run it again.

## Expected output
### `worked_examples.py`
```
1. A picture is a block of numbers
----------------------------------
shape of the cat photo (channels, height, width): (3, 300, 451)
how many numbers: 405900
one pixel of the fur (red, green, blue): [142, 107, 79]
the edge of the eye, 8 by 8 pixels:
[[17 17 15 25 46 64 56 55]
 [ 9  9  7 11 35 65 62 66]
 [12 10  8 10 25 68 64 70]
 [ 7 10 10  9 20 64 63 75]
 [ 9  8  8  6 16 28 29 61]
 [ 6  7  8  7 11 12 18 59]
 [ 8  6  6  8  6  9 15 52]
 [ 6  6  7  6  9 10  9 33]]
small picture, 10 wide, 5 high: 150 numbers
phone photo, 12 million pixels: 36000000 numbers

2. One convolution, step by step
--------------------------------
the tiny picture:
[[0 0 0 9 9]
 [0 0 0 9 9]
 [0 0 0 9 9]
 [0 0 0 9 9]
 [0 0 0 9 9]]
the filter:
[[-1  0  1]
 [-1  0  1]
 [-1  0  1]]
the feature map:
[[ 0 27 27]
 [ 0 27 27]
 [ 0 27 27]]

3. Counting the parameters of the small network
-----------------------------------------------
one filter of block one: 28
block one: 448
block two: 4640
head     : 20490
together : 25578

4. From scores to percentages (softmax)
---------------------------------------
scores  : [2.  1.  0.1]
positive: [7.4 2.7 1.1]  total: 11.2
percent : [66 24 10]

5. Intersection over union (IoU)
--------------------------------
two boxes of 24 squares: shared 16, together 32, IoU 0.5
two boxes of 10 squares: shared 5, together 15, IoU 0.33

6. From a score to a decision
-----------------------------
corgi photo: 91.7% -> accept
old cars: 57.3% -> ask a person
```

### `formulas_in_code.py`
```
1. Convolution:  S(y, x) = sum of K times I
-------------------------------------------
[[ 0. 27. 27.]
 [ 0. 27. 27.]
 [ 0. 27. 27.]]
5 pixels, no padding : 3
32 pixels, padding 1 : 32

2. Softmax:  p = e^z / sum of all e^z
-------------------------------------
[0.66 0.24 0.1 ]

3. The loss:  L = -ln(p of the right answer)
--------------------------------------------
right answer got 99%: loss 0.01
right answer got 66%: loss 0.42
right answer got 10%: loss 2.30

4. Gradient descent:  w = w - rate * slope
------------------------------------------
w = 1.00  loss = 16.00
w = 2.60  loss =  0.64
w = 2.92  loss =  0.03
w = 2.98  loss =  0.00
with a learning rate of 0.3:
w = 1.00  loss = 16.0
w = 5.80  loss = 31.4
w = -0.92  loss = 61.5
w = 8.49  loss = 120.5

5. Attention:  softmax(Q K^T / sqrt(d)) V
-----------------------------------------
scores : [2. 1. 0.]
weights: [0.67 0.24 0.09]
result : 14.2

6. Intersection over union
--------------------------
iou(a, b) = 0.5
far apart = 0.0
```

### `networks.py`
```
SMALL NETWORK
input      3 x 32 x 32
block one  16 x 32 x 32
pooling    16 x 16 x 16
block two  32 x 16 x 16
pooling    32 x 8 x 8
head       10
parameters: 448 + 4,640 + 20,490 = 25,578

THE SAME NETWORK, WRITTEN IN THE SHORT WAY
Conv2d [1, 16, 32, 32]
ReLU [1, 16, 32, 32]
MaxPool2d [1, 16, 16, 16]
Conv2d [1, 32, 16, 16]
ReLU [1, 32, 16, 16]
MaxPool2d [1, 32, 8, 8]
Flatten [1, 2048]
Linear [1, 10]
parameters: 25,578

VISION TRANSFORMER ViT-B/16
input      3 x 224 x 224
tokens     197 x 768   (14 x 14 patches and one answer token)
one block  7,087,872 parameters, twelve of them
parameters: 86,567,656
that is 3,384 times the small network
```

### `train_small_network.py`
```
before the first lesson: 10.8%
round  1: 89.9% right on new digits
round  2: 94.5% right on new digits
round  3: 94.9% right on new digits
round  4: 96.9% right on new digits
round  5: 96.5% right on new digits
round  6: 97.0% right on new digits
round  7: 97.1% right on new digits
round  8: 97.4% right on new digits
round  9: 97.3% right on new digits
round 10: 97.5% right on new digits
round 11: 97.4% right on new digits
round 12: 97.4% right on new digits
light at 100%: 97.4%
light at 50%: 85.0%
light at 35%: 31.9%
```

### `train_small_network.py --shortcut`
```
before the first lesson: 12.7%
round  1: 100.0% right on new digits
round  2: 100.0% right on new digits
round  3: 100.0% right on new digits
round  4: 100.0% right on new digits
round  5: 100.0% right on new digits
round  6: 100.0% right on new digits
round  7: 100.0% right on new digits
round  8: 100.0% right on new digits
round  9: 100.0% right on new digits
round 10: 100.0% right on new digits
round 11: 100.0% right on new digits
round 12: 100.0% right on new digits
digits on paper in another colour: 0.1%
empty labels, one per colour, the network says: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
and it is this sure: ['99.9%', '100.0%', '100.0%', '99.9%', '100.0%', '100.0%', '100.0%', '100.0%', '100.0%', '100.0%']
```

Training starts with random numbers, so your percentages can differ a little.

## The words of this video
| Word | Meaning |
|---|---|
| pixel | one small square of a picture; in a colour picture it holds three numbers |
| tensor | a block of numbers with a shape, for example 3 x 224 x 224 |
| weight, parameter | a number inside the model that it learns from examples |
| feature map | the result of one window that slid over the whole picture |
| attention | every piece of the picture asks the other pieces what matters for it |
| IoU | the shared area of two boxes, divided by the area that they cover together |
| shortcut | the model uses something easy that has nothing to do with the task |

## The formulas of this video
| Formula | In words |
|---|---|
| `S(y, x) = sum of K(i, j) x I(y + i, x + j)` | convolution: lay the filter on the picture, multiply each pair, add up |
| `new width = (width + 2 x padding - filter) / step + 1` | how large the new picture is |
| `p = e^z / sum of all e^z` | softmax: scores become percentages |
| `loss = -ln(p)` | cross-entropy: small when the right answer got a lot, large when it got little |
| `w = w - learning rate x slope` | gradient descent: one small step downhill |
| `attention = softmax(Q K^T / sqrt(d)) V` | compare, make percentages, mix |
| `IoU = shared area / area of both together` | how well two boxes match |
