# AI in Computer Vision 11: Modern Convolutional Networks, From ResNet to ConvNeXt-V2

Code for the eleventh video of the course. It takes a convolution apart, rebuilds the blocks of ResNet, MobileNet and ConvNeXt-V2, measures their speed, trains small networks, and finds traffic lights in a large photo.

## What the video covers
Inductive biases (locality and translation equivariance), what attention costs on large pictures, depthwise and pointwise convolutions, the ResNet bottleneck, the MobileNet inverted residual, the eight steps from ResNet to ConvNeXt with its 7 x 7 kernels, masked autoencoders, feature collapse, Global Response Normalization, and two examples: a self-driving car and a drone.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand: pairs, depthwise weights, blocks, layer norm, GELU, and Global Response Normalization. |
| `code/blocks.py` | The four blocks: ResNet bottleneck, MobileNet inverted residual, ConvNeXt, and ConvNeXt-V2 with GRN. Every shape and every weight is printed. |
| `code/speed.py` | Parameters against real time, and a ConvNeXt block against attention, for larger and larger pictures. |
| `code/train_small.py` | Four small convolutional networks and a small transformer learn from ImageNette, with all photos and with one tenth of them. |
| `code/street.py` | ConvNeXt-Tiny slides over a large street photo, and finds the traffic lights. |
| `code/load_imagenette.py` | Loads ImageNette. The first run downloads about 95 MB. |
| `code/small_nets.py` | The small networks and the training loop that `train_small.py` uses. |
| `data/` | Two photos for the scripts. Downloads and results land here too. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. No graphics card is needed, but `train_small.py` needs patience without one: about ninety minutes for all seven runs. You can also start only one of them, for example `python code/train_small.py mobilenet`. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/blocks.py
python code/speed.py
python code/train_small.py
python code/street.py
```

## Expected output
### `worked_examples.py`
```
224 x 224 pixels: 196 patches, 38,416 pairs for attention, 9,604 looks for a 7 x 7 window
896 x 896 pixels: 3,136 patches, 9,834,496 pairs for attention, 153,664 looks for a 7 x 7 window
4 times as wide and high: 16 times the convolution work, 256 times the attention work
normal: 3 * 3 * 128 * 128 = 147,456
every channel alone: 3 * 3 * 128 = 1,152   the meeting (1 x 1): 128 * 128 = 16,384   together 17,536
8.4 times fewer;  1/d + 1/k^2 = 0.119 = 0.119
bottleneck: 16,384 + 36,864 + 16,384 = 69,632   two normal ones: 1,179,648   (17 times more)
inverted residual: 3,456 + 1,296 + 3,456 = 8,208
64 maps: normal 36,864   depthwise 576 + 4,096 = 4,672
96 maps: normal 7 x 7 451,584   depthwise 7 x 7 4,704   depthwise 3 x 3 864
layer norm of 2, 4, 6: mean 4.0  spread 1.63  result [-1.22  0.    1.22]
GELU of -2, -1, 0, 1, 2: [-0.05, -0.16, 0.0, 0.84, 1.95]
ConvNeXt-V2 block: 4,800 + 192 + 37,248 + 768 + 36,960 = 79,968
GRN step 1, strength: [5. 2. 2.]   mean 3.0
GRN step 2, share   : [1.67 0.67 0.67]
GRN step 3, the 4 of the first map becomes 6.67   the 2 of the third map becomes 1.33
quiz, GRN with strengths 8, 2, 2: shares [2.  0.5 0.5]
```

### `blocks.py`
```
ResNet bottleneck: (1, 256, 56, 56) goes in
  Conv2d 1 x 1                       (1, 64, 56, 56)        16,384
  BatchNorm2d                        (1, 64, 56, 56)           128
  Conv2d 3 x 3                       (1, 64, 56, 56)        36,864
  BatchNorm2d                        (1, 64, 56, 56)           128
  Conv2d 1 x 1                       (1, 256, 56, 56)       16,384
  BatchNorm2d                        (1, 256, 56, 56)          512
  all weights: 70,400
MobileNet inverted residual: (1, 24, 56, 56) goes in
  Conv2d 1 x 1                       (1, 144, 56, 56)        3,456
  BatchNorm2d                        (1, 144, 56, 56)          288
  Conv2d 3 x 3, every channel alone  (1, 144, 56, 56)        1,296
  BatchNorm2d                        (1, 144, 56, 56)          288
  Conv2d 1 x 1                       (1, 24, 56, 56)         3,456
  BatchNorm2d                        (1, 24, 56, 56)            48
  all weights: 8,832
ConvNeXt-V2 block: (1, 96, 56, 56) goes in
  Conv2d 7 x 7, every channel alone  (1, 96, 56, 56)         4,800
  LayerNorm                          (1, 96, 56, 56)           192
  Conv2d 1 x 1                       (1, 384, 56, 56)       37,248
  GRN                                (1, 384, 56, 56)          768
  Conv2d 1 x 1                       (1, 96, 56, 56)        36,960
  all weights: 79,968
in (1, 96, 56, 56)  out (1, 96, 56, 56)
```

### `speed.py`
```
96 maps in, 96 maps out, 56 x 56 places
  normal 3 x 3                     83,040 weights    3.95 ms
  normal 7 x 7                    451,680 weights   17.93 ms
  depthwise 3 x 3, then 1 x 1      10,272 weights    0.82 ms
  depthwise 7 x 7, then 1 x 1      14,112 weights    1.00 ms
  ResNet bottleneck, 24 inside     10,080 weights    1.21 ms
  MobileNet block, 576 inside     118,272 weights    9.32 ms
  ConvNeXt-V2 block, 384 inside    79,968 weights    9.41 ms
a larger and larger picture, cut into patches of 16 x 16 pixels
   224 x 224     196 places       38,416 pairs   ConvNeXt block     0.8 ms   attention      0.3 ms
   448 x 448     784 places      614,656 pairs   ConvNeXt block     2.8 ms   attention      2.8 ms
   896 x 896   3,136 places    9,834,496 pairs   ConvNeXt block     9.6 ms   attention     41.3 ms
  1792 x 1792 12,544 places  157,351,936 pairs   ConvNeXt block    82.4 ms   attention    771.0 ms
```

### `train_small.py`
```
resnet                 450,438 weights   9,469 photos   12 epochs   right for 76.6 % of 3,925 new photos
mobilenet              425,470 weights   9,469 photos   12 epochs   right for 82.6 % of 3,925 new photos
convnext_without_grn   426,982 weights   9,469 photos   12 epochs   right for 73.6 % of 3,925 new photos
convnext               431,014 weights   9,469 photos   12 epochs   right for 73.4 % of 3,925 new photos
vit                    480,874 weights   9,469 photos   12 epochs   right for 68.6 % of 3,925 new photos
convnext               431,014 weights     947 photos   60 epochs   right for 49.2 % of 3,925 new photos
vit                    480,874 weights     947 photos   60 epochs   right for 48.3 % of 3,925 new photos
```

### `street.py`
```
street_day.jpg      320 pixels wide -> map 10 x  7   traffic light: 2 spots, the best one 100 %
street_day.jpg     1164 pixels wide -> map 36 x 27   traffic light: 4 spots, the best one 100 %
street_night.jpg    320 pixels wide -> map 10 x  7   traffic light: 1 spots, the best one 90 %
street_night.jpg   1164 pixels wide -> map 36 x 27   traffic light: 2 spots, the best one 96 %
saved the heat maps in data/
```

The times of `speed.py` depend on your computer. What stays the same is the way they grow: attention grows with the square of the number of patches.

In `train_small.py`, the MobileNet blocks win, and Global Response Normalization makes no difference. This is a real result, not a mistake. ConvNeXt was made for large networks and long training, and GRN for networks that first learn with hidden patches. Every network was trained once, so small differences of about one percent mean nothing.

## The formulas of this video
| Formula | In words |
|---|---|
| `k * k * C * D` | the weights of a normal convolution: window times channels in times channels out |
| `k * k * C + C * D` | the depthwise separable way: every channel alone, then the meeting |
| `1 / D + 1 / (k * k)` | how much is left of the weights |
| `(x - mean) / spread` | layer norm: all channels of one place |
| `G_i = sqrt(sum of X_i ** 2)` | GRN, step 1: how strong is channel i? |
| `N_i = G_i / mean of all G` | GRN, step 2: how strong, compared with the others? |
| `new = gamma * X_i * N_i + beta + X_i` | GRN, step 3: the strong ones get stronger |

## The words of this video
| Word | Meaning |
|---|---|
| inductive bias | knowledge that is built into the plan of a network, before it learns |
| depthwise convolution | every channel has its own small filter, and looks only at itself |
| pointwise convolution | a window of one pixel that mixes all channels |
| inverted bottleneck | narrow, wide, narrow: the thinking happens in the wide part |
| feature collapse | many channels are dead, always bright, or all the same |
| Global Response Normalization | a small layer that lets the channels compete |

## Read more
- K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition", 2015
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks", 2018
- Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell and S. Xie, "A ConvNet for the 2020s", 2022
- S. Woo, S. Debnath, R. Hu, X. Chen, Z. Liu, I. S. Kweon and S. Xie, "ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders", 2023
