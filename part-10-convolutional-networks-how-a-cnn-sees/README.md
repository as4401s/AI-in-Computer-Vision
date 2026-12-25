# AI in Computer Vision 10: Convolutional Networks, How a CNN Sees

Code for the tenth video of the course. It slides a small window over a photo, builds a convolutional network layer by layer, compares four famous networks, fine-tunes ResNet-18, and asks a network where it looked.

## What the video covers
Convolution as a sliding window, filters and feature maps, translation equivariance, padding, stride and the size formula, pooling, the receptive field, LeNet-5, AlexNet, VGG and ResNet with skip connections, the classification head, transfer learning and fine-tuning, Grad-CAM, and two examples: small chest X-rays and a conveyor belt in a warehouse.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand: the stamp, the feature map, the size formula, pooling, the receptive field, and all parameter counts. |
| `code/conv_by_hand.py` | A convolution with two loops, checked against PyTorch. Then the photo moves by 40 pixels, and the feature map moves with it. |
| `code/small_cnn.py` | A small convolutional network, with the shape after every layer, against a network without convolution that has the same number of weights. |
| `code/lenet.py` | LeNet-5 of 1998 on handwritten digits, and what happens to three networks when the digits move to the side. |
| `code/skip_connection.py` | 58 layers without and with skip connections, trained with the same photos. |
| `code/compare_networks.py` | LeNet-5, AlexNet, VGG-16 and ResNet-18: layers, weights, and ResNet-18 step by step. |
| `code/transfer.py` | Transfer learning with 100 photos for every name: from zero, new head only, and fine-tuned. |
| `code/grad_cam.py` | Grad-CAM in a few lines: where did ResNet-18 look when it said "cat"? |
| `code/class_map.py` | The whole ResNet-18 slides over a conveyor belt and answers for every place. |
| `code/xray.py` | Fine-tuning on small chest X-rays, Grad-CAM, and a network that learns to cheat with a mark in the corner. Not for medical use. |
| `code/load_cifar.py`, `code/load_mnist.py` | Load CIFAR-10 and MNIST. The first run downloads about 170 MB and 12 MB. |
| `data/` | Three small photos for the scripts. Downloads and results land here too. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. No graphics card is needed, but `transfer.py` and `xray.py` need some patience without one: about fifteen minutes each. Open a terminal in this folder.

```
pip install -r ../requirements.txt
pip install medmnist
python code/worked_examples.py
python code/conv_by_hand.py
python code/small_cnn.py
python code/lenet.py
python code/skip_connection.py
python code/compare_networks.py
python code/transfer.py
python code/grad_cam.py
python code/class_map.py
python code/xray.py
```

`medmnist` is needed only for the first run of `xray.py`, because it downloads the X-rays.

## Expected output
### `worked_examples.py`
```
edge under the filter: 27   flat wall under the filter: 0
picture 5 x 6, feature map:
 [[ 0 27 27  0]
 [ 0 27 27  0]
 [ 0 27 27  0]]
32 filters of 3 x 3 for 3 colours: 896
a full layer for the same sizes  : 100,696,064
photo 224 x 224 x 3 into 1,000 neurons: 150,528,000
32 pixels, filter 3, no padding  : 30
32 pixels, filter 3, padding 1   : 32
224 pixels, filter 7, padding 3, stride 2: 112
exercise: 64 pixels, filter 5, padding 2 : 64  then pooling: 32
max pooling: [[5, 2], [2, 8]]
receptive field after every layer: [3, 4, 8, 10, 18, 22]
small network: [896, 18496, 73856, 20490] together 113,738
LeNet-5: [156, 2416, 48120, 10164, 850] together 61,706
the three full layers of AlexNet: ['37,752,832', '16,781,312', '4,097,000'] together 58,631,144 = 96 % of 61,100,840
one 7 x 7: 200,704   three 3 x 3: 110,592
without skip connection: 0.0000000001   with skip connection: 2.59
```

### `conv_by_hand.py`
```
photo (320, 320) -> feature map (318, 318)
largest difference to PyTorch: 0.000000000000
photo moved by 40 pixels, feature map moved by 40 pixels, largest difference: 0.000000000000
saved data/feature_map.png
```

### `small_cnn.py`
```
one photo       (1, 3, 32, 32)
Conv2d     ->  (1, 32, 32, 32)    weights 896
ReLU       ->  (1, 32, 32, 32)    weights 0
MaxPool2d  ->  (1, 32, 16, 16)    weights 0
Conv2d     ->  (1, 64, 16, 16)    weights 18,496
ReLU       ->  (1, 64, 16, 16)    weights 0
MaxPool2d  ->  (1, 64, 8, 8)      weights 0
Conv2d     ->  (1, 128, 8, 8)     weights 73,856
ReLU       ->  (1, 128, 8, 8)     weights 0
MaxPool2d  ->  (1, 128, 4, 4)     weights 0
Flatten    ->  (1, 2048)          weights 0
Linear     ->  (1, 10)            weights 20,490
all weights: 113,738
without convolution, 114,081 weights
  epoch  1  loss 1.702  validation 43.3 %  (1 s)
  epoch  2  loss 1.559  validation 45.7 %  (2 s)
  epoch  3  loss 1.503  validation 46.9 %  (1 s)
  epoch  4  loss 1.469  validation 46.6 %  (1 s)
  epoch  5  loss 1.445  validation 48.7 %  (1 s)
  epoch  6  loss 1.430  validation 47.8 %  (1 s)
  epoch  7  loss 1.412  validation 48.2 %  (1 s)
  epoch  8  loss 1.395  validation 48.8 %  (1 s)
  epoch  9  loss 1.385  validation 49.1 %  (1 s)
  epoch 10  loss 1.322  validation 50.6 %  (2 s)
  epoch 11  loss 1.311  validation 51.0 %  (2 s)
  epoch 12  loss 1.307  validation 50.8 %  (1 s)
  final test: right for 50.3 % of 10,000 photos
with convolution, 113,738 weights
  epoch  1  loss 1.401  validation 61.6 %  (44 s)
  epoch  2  loss 1.025  validation 67.1 %  (42 s)
  epoch  3  loss 0.887  validation 70.3 %  (38 s)
  epoch  4  loss 0.802  validation 73.1 %  (34 s)
  epoch  5  loss 0.739  validation 74.0 %  (34 s)
  epoch  6  loss 0.688  validation 74.6 %  (51 s)
  epoch  7  loss 0.642  validation 74.1 %  (52 s)
  epoch  8  loss 0.607  validation 75.5 %  (50 s)
  epoch  9  loss 0.580  validation 76.5 %  (49 s)
  epoch 10  loss 0.465  validation 77.7 %  (42 s)
  epoch 11  loss 0.441  validation 77.4 %  (36 s)
  epoch 12  loss 0.425  validation 77.9 %  (48 s)
  final test: right for 76.5 % of 10,000 photos
saved data/small_cnn.pt
```

### `lenet.py`
```
one digit       (1, 1, 28, 28)
Conv2d     ->  (1, 6, 28, 28)     weights 156
ReLU       ->  (1, 6, 28, 28)     weights 0
AvgPool2d  ->  (1, 6, 14, 14)     weights 0
Conv2d     ->  (1, 16, 10, 10)    weights 2,416
ReLU       ->  (1, 16, 10, 10)    weights 0
AvgPool2d  ->  (1, 16, 5, 5)      weights 0
Conv2d     ->  (1, 120, 1, 1)     weights 48,120
ReLU       ->  (1, 120, 1, 1)     weights 0
Flatten    ->  (1, 120)           weights 0
Linear     ->  (1, 84)            weights 10,164
ReLU       ->  (1, 84)            weights 0
Linear     ->  (1, 10)            weights 850
784, 128, 10      101,770 weights   moved by  0 px 97.7 %  1 px 95.7 %  2 px 84.0 %  3 px 60.5 %  4 px 36.6 %
LeNet-5            61,706 weights   moved by  0 px 98.9 %  1 px 98.3 %  2 px 96.4 %  3 px 88.3 %  4 px 69.6 %
only convolution   98,442 weights   moved by  0 px 98.3 %  1 px 98.2 %  2 px 98.2 %  3 px 98.1 %  4 px 97.9 %
```

### `skip_connection.py`
```
10 layers, without skip connections, 19,306 weights: loss 2.07 -> 1.28
    [2.07, 1.87, 1.75, 1.7, 1.72, 1.6, 1.53, 1.5, 1.5, 1.42, 1.43, 1.41, 1.32, 1.32, 1.28]
58 layers, without skip connections, 131,434 weights: loss 2.31 -> 2.29
    [2.31, 2.31, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3, 2.3, 2.29, 2.29, 2.29]
58 layers, with skip connections, 131,434 weights: loss 2.65 -> 1.38
    [2.65, 2.23, 2.04, 1.91, 1.85, 1.75, 1.7, 1.65, 1.61, 1.57, 1.48, 1.47, 1.45, 1.38, 1.38]
guessing between ten answers has a loss of 2.30
```

### `compare_networks.py`
```
LeNet-5    layers  5   weights      61,706   in the full layers 18 %
AlexNet    layers  8   weights  61,100,840   in the full layers 96 %
VGG-16     layers 16   weights 138,357,544   in the full layers 89 %
ResNet-18  layers 18   weights  11,689,512   in the full layers 4 %
ResNet-18, one photo (1, 3, 224, 224)
  conv1    -> (1, 64, 112, 112)    weights 9,408
  bn1      -> (1, 64, 112, 112)    weights 128
  relu     -> (1, 64, 112, 112)    weights 0
  maxpool  -> (1, 64, 56, 56)      weights 0
  layer1   -> (1, 64, 56, 56)      weights 147,968
  layer2   -> (1, 128, 28, 28)     weights 525,568
  layer3   -> (1, 256, 14, 14)     weights 2,099,712
  layer4   -> (1, 512, 7, 7)       weights 8,393,728
  avgpool  -> (1, 512, 1, 1)       weights 0
  fc       -> (1, 1000)            weights 513,000
```

### `transfer.py`
```
photos to learn from: 1000   new photos: 2000
from zero      11,181,642 weights learn   right for 46.7 % of the new photos
new head only       5,130 weights learn   right for 68.2 % of the new photos
fine-tuned     11,181,642 weights learn   right for 71.9 % of the new photos
```

### `grad_cam.py`
```
photo (1, 3, 320, 640)
golden retriever  map (10, 20), 96 % of the heat on the left photo, 4 % on the right photo
Egyptian cat      map (10, 20), 3 % of the heat on the left photo, 97 % on the right photo
saved data/grad_cam_retriever.jpg and data/grad_cam_cat.jpg
```

### `class_map.py`
```
belt_1.jpg (540, 960, 3) -> map (1000, 17, 30)
  Granny Smith 100 % at pixel x = 656, y = 334
  bell pepper  100 % at pixel x = 528, y = 334
belt_2.jpg (540, 960, 3) -> map (1000, 17, 30)
  pineapple    100 % at pixel x = 592, y = 175
saved the heat maps in data/
```

### `xray.py`
```
training X-rays: 4708  healthy 1214  pneumonia 3494  test: 624
honest network : right 83.8 %, pneumonia found 386 of 390, healthy recognised 137 of 234
with the mark  : right 100.0 %, pneumonia found 390 of 390, healthy recognised 234 of 234
mark taken away: right 38.1 %, pneumonia found 4 of 390, healthy recognised 234 of 234
healthy + mark : right 0.0 %, pneumonia found 0 of 0, healthy recognised 0 of 234
saved data/xray_grad_cam.jpg
```

In the video, `transfer.py` shows 47.1 %, 68.2 % and 72.1 %. That was our first run. The output above is a second run of the same code: 46.7 %, 68.2 % and 71.9 %. Small differences like this are normal, because the order of the additions can change from run to run.

Our numbers for CIFAR-10 come from a copy of the photos that was stored as JPEG files. With the original files, and with other versions of PyTorch, the numbers are slightly different. The order of the results stays the same.

## The formulas of this video
| Formula | In words |
|---|---|
| `y[i, j] = sum over m, n of x[i + m, j + n] * w[m, n] + b` | press the filter on one place, multiply every pair, add everything up |
| `size = (n + 2p - k) / s + 1` | how large the feature map is (round down after the division) |
| `(k * k * channels_in + 1) * filters` | the parameters of one convolution |
| `y = F(x) + x` | a residual block: two convolutions, plus the skip connection |
| `alpha_k = mean of d score / d A_k` | Grad-CAM, step 1: how important is feature map k for this answer? |
| `heat = ReLU(sum of alpha_k * A_k)` | Grad-CAM, step 2: add up the maps, and keep only what speaks for the answer |

## The words of this video
| Word | Meaning |
|---|---|
| filter | a small square of weights that slides over the picture |
| feature map | the new picture that a filter makes: it shows where something was found |
| stride | how many pixels the window moves in one step |
| pooling | keeps only the largest number of every small square |
| receptive field | the part of the photo that one number can see |
| skip connection | a shortcut that adds the input of a block to its output |
| transfer learning | starting with a network that has already learned from many other photos |

## Read more
- Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition", 1998
- A. Krizhevsky, I. Sutskever and G. Hinton, "ImageNet Classification with Deep Convolutional Neural Networks", 2012
- K. Simonyan and A. Zisserman, "Very Deep Convolutional Networks for Large-Scale Image Recognition", 2014
- K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition", 2015
- R. R. Selvaraju and others, "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization", 2017
- J. R. Zech and others, "Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs", PLOS Medicine, 2018
