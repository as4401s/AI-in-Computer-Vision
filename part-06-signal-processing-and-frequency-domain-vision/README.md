# AI in Computer Vision 6: Signal Processing and Frequency-Domain Vision

Code for the sixth video of the course. It finds the edges of a real photo, splits pictures into waves with the Fourier transform, repairs a brain scan by removing two dots, shows what goes wrong when a picture is made smaller, and trains two small networks with and without a blur in the pooling.

## What the video covers
Filters (mean, Gaussian), convolution and correlation, the gradient, Sobel and Scharr, one wave and the sum of waves, the discrete Fourier transform by hand, the spectrum, amplitude and phase, low-pass filters and ringing, the convolution theorem and the speed of the FFT, notch filters, aliasing and the sampling theorem, shrinking a picture correctly, strides and shift invariance in networks, anti-aliased pooling, the Laplacian and the Laplacian of Gaussian, Canny step by step, Gaussian and Laplacian pyramids, the bilateral filter, and k-space of an MRI scanner.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. |
| `code/edges.py` | Sobel, Scharr, and Canny's detector built step by step, on a real photo of a guitar. |
| `code/waves.py` | The equaliser for pictures, the swap of the phase, the repair of a brain scan, folding, and the speed test. |
| `code/aliasing.py` | Makes a photo of a cloth smaller in three ways, and moves a photo of a waterfall pixel by pixel in front of ResNet-18. |
| `code/train_blurpool.py` | Trains two small networks on digits: normal max pooling, and max pooling with a blur. |
| `code/pyramid_and_bilateral.py` | A Laplacian pyramid without any loss, and two filters against noise. |
| `data/` | The photos, one slice of a brain, and the digits. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/edges.py
python code/waves.py
python code/aliasing.py
python code/train_blurpool.py
python code/pyramid_and_bilateral.py
```

`aliasing.py` downloads the network once (45 MB). `train_blurpool.py` needs a few minutes. The pictures are saved in `data/`.

## Expected output
### `worked_examples.py`
```
sum 135  mean 15.0
Gaussian weights [1.   0.61 0.14]
[0 3 2 1 0]
[0 1 2 3 0]
tensor([0., 3., 2., 1., 0.])
Sobel answer 320
strength 50.0  direction 53.1 degrees
strength 100.0  direction 53.1 degrees
mean 5.0
slow wave 0
quick wave 4.0
NumPy says [5. 0. 4. 0.]
needed: more than 600 pixels. False boards: 100
normal  [0.0, 1.0, 0.0, 1.0] [1.0, 1.0, 1.0, 1.0]
blurred [0.5, 1.0, 0.5, 1.0] [0.75, 0.75, 0.75, 0.75]
dark side 80  bright side -80
weights [1.   0.98 0.  ]  new value 102.0  simple mean 134.7
```

### `edges.py`
```
828.0 106.0
Sobel: the direction is wrong by up to 3.24 degrees
Scharr: the direction is wrong by up to 0.29 degrees
above the low limit: 68723  after thinning: 23421
certain: 6179  in between: 17242  of these connected: 8004
OpenCV finds 14102 edge pixels
94 % of ours are the same
noise: 69 % of the pixels look like an edge
noise, then Gaussian: 14 % of the pixels look like an edge
```

### `waves.py`
```
waves kept: 1.1 %
mean error: 6.6
    10 of 262144 waves: mean error 34.5
   100 of 262144 waves: mean error 18.4
  1000 of 262144 waves: mean error 8.8
 10000 of 262144 waves: mean error 3.8
error with stripes: 0.0416, after the repair: 0.0016
waves: 0.06 s, sliding window: 9.4 s, largest difference: 4e-11
```

The time depends on your computer. What stays the same: the way over the waves is about one hundred times faster, and both ways give the same picture.

### `aliasing.py`
```
(256, 341) 55.1
(256, 341) 47.4
(256, 341) 31.3
moved by 5 pixels: suspension bridge 51 %, answer: suspension bridge
moved by 6 pixels: suspension bridge 52 %, answer: suspension bridge
moved by 7 pixels: suspension bridge 10 %, answer: fountain
moved by 8 pixels: suspension bridge 27 %, answer: fountain
the answer changes 14 times in 32 steps
```

### `train_blurpool.py`
```
torch.Size([1, 16, 16, 16])
normal:    24170 parameters, right 95.9 %, always the same answer 87.3 %
with blur: 24170 parameters, right 97.7 %, always the same answer 98.2 %
```

The training uses random numbers, so your numbers can look a little different.

### `pyramid_and_bilateral.py`
```
largest error: 0
between -5 and 5: 85 %
sizes: [512, 256, 128, 64, 32, 16]  memory: 1.33
noisy: typical error 17.6
gauss: typical error 7.6
bilateral: typical error 7.0
```

## The formulas of this video
| Formula | In words |
|---|---|
| `w = e^(-d^2 / (2 sigma^2))` | Gaussian weight: near neighbours count more |
| `(f * g)[x] = sum of f[x - i] x g[i]` | convolution: turn the filter round, multiply, add |
| `strength = sqrt(gx^2 + gy^2)` | how steep the edge is |
| `direction = atan2(gy, gx)` | where the brightness grows |
| `F[k] = sum of f[x] x e^(-i 2 pi k x / N)` | discrete Fourier transform: how much of wave k is in the row |
| `f * g = inverse F( F(f) x F(g) )` | convolution theorem: multiply the waves instead of moving a window |
| `sampling > 2 x highest frequency` | more than two pixels for every wave |
| `false = abs(true - sampling)` | the wrong wave that appears if there are too few pixels |
| `memory = 1 + 1/4 + 1/16 + ... = 4/3` | a whole pyramid needs only one third more |
| `w = near x similar` | bilateral filter: a neighbour counts if it is near and has a similar value |

## The words of this video
| Word | Meaning |
|---|---|
| frequency | how many waves fit into a piece of the picture |
| amplitude, phase | how strong a wave is, and where it starts |
| spectrum | the map of all waves: slow ones in the middle, quick ones outside |
| low-pass, high-pass | keep the slow waves, keep the quick waves |
| aliasing | false patterns, because there are too few pixels for the waves |
| stride | how many pixels a filter jumps at a time |
| non-maximum suppression | keep only the top of the edge, so that it gets one pixel thin |
| hysteresis | two limits: a weak edge stays only if it touches a strong one |
| pyramid | the same picture in many sizes |
| k-space | the waves that an MRI scanner measures |
