# AI in Computer Vision 54: Production vision, ONNX, 8 bits and serving

Code for the fifty-fourth video of the course. How do you make a model run in a few milliseconds on a camera, a car or a drone?

A small drone flies through a wood, and its network needs 242 milliseconds for one picture. In this time, it flies one and a half metres with closed eyes. So we pack a suitcase: the same network, but smaller, lighter and faster.

## What the video covers
Latency and throughput, torch.export and ONNX, dynamic axes, layer fusion, auto-tuning and TensorRT, FP16 and INT8, calibration (from min to max, and with entropy), the quantised convolution, quantisation-aware training with the straight-through estimator, Core ML and MLX, Triton, a chain of four stations (decode, detect, track, segment), dynamic batching, and what comes after the flight (drift, shadow mode).

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/export_onnx.py` | **PyTorch to ONNX**, with dynamic axes. And it checks that both give the same answer. |
| `code/small_cars.py` | **32 bits to 8 bits.** The car finder on the whole map, with bad and with good examples for the calibration. |
| `code/speed.py` | Latency and throughput: PyTorch, ONNX Runtime without and with its tricks, and 8 bits. |
| `code/entropy.py` | Where should the ruler end? Calibration with entropy, step by step. |
| `code/quantise.py` | ResNet-18 and MobileNetV2 in 8 bits, tested with ImageNette. |
| `code/qat.py` | 8, 4, 3 and 2 bits: rounded afterwards, and with practice. |
| `code/serve.py` | The chain of four stations, and the bus (dynamic batching). |
| `code/late.py`, `code/fly_wood.py` | The drone in the wood, when its eyes are late. |
| `code/small_nets.py` | Our small networks. |
| `data/` | The map, eight training pictures with cars, and the trained numbers. The ONNX files are written by the scripts. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py

pip install torch torchvision onnx onnxscript onnxruntime opencv-python scikit-learn
python export_onnx.py              # first. It writes cars.onnx and cutter.onnx
python small_cars.py               # second. It writes cars_int8.onnx
python speed.py
python entropy.py
python serve.py chain
python serve.py bus
python qat.py

# with real photos: download ImageNette from fast.ai (imagenette2-320.tgz, 340 MB) and unpack it
EVERY=4 python quantise.py path/to/imagenette2-320 resnet18

# the drone in the wood (about ten minutes for twenty woods)
pip install mujoco transformers
python late.py make
python late.py depth.onnx 242 6 0-20
python late.py depth_int8.onnx 131 6 0-20
```

## Expected output
Times are different on every computer, and a bit different every time. These come from two processor cores, without a graphics card.

`python export_onnx.py`
```
steps in the file: {'Conv': 14, 'Relu': 13, 'Resize': 3, 'Concat': 3}
the input: ['many', 3, '32*high', '32*wide']
797,317 numbers, 3.2 MB
1 pictures of 640 x 640: answer (1, 5, 160, 160), biggest difference 0.000004
4 pictures of 320 x 320: answer (4, 5, 80, 80), biggest difference 0.000004
```

`python small_cars.py`
```
32 bits                          3.24 MB,  33.6 ms per tile, 9 cars: 0.99 0.88 0.87 0.82 0.81 0.80 0.75 0.68 0.64
8 bits, examples without cars    0.86 MB,  14.4 ms per tile, 7 cars: 0.75 0.73 0.72 0.69 0.64 0.61 0.61
8 bits, examples with cars       0.86 MB,  15.1 ms per tile, 10 cars: 0.95 0.88 0.87 0.82 0.82 0.81 0.76 0.67 0.66 0.60
```
The tenth one is a round white roof. Before, it had 0.585, and now it has 0.602. So after the quantisation, check your limit again.

`python speed.py`
```
PyTorch                      42.8 ms, the slowest 1 of 100: 51.4 ms. At 10 metres per second, that's 0.43 metres
ONNX Runtime, no tricks      54.0 ms, the slowest 1 of 100: 71.7 ms. At 10 metres per second, that's 0.54 metres
ONNX Runtime                 30.8 ms, the slowest 1 of 100: 40.7 ms. At 10 metres per second, that's 0.31 metres
ONNX Runtime, 8 bits         14.9 ms, the slowest 1 of 100: 19.5 ms. At 10 metres per second, that's 0.15 metres
  1 at once:    16.1 ms until all are ready,   62.2 pictures per second
  2 at once:    33.6 ms until all are ready,   59.6 pictures per second
  4 at once:    56.5 ms until all are ready,   70.8 pictures per second
  8 at once:   118.2 ms until all are ready,   67.7 pictures per second
 16 at once:   243.0 ms until all are ready,   65.8 pictures per second
```

`python entropy.py`
```
7,086,343 values. The biggest one: 14.0. And 99.86% are smaller than 5
the best end: 8.1. Only 654 values are cut off
one step with the biggest value: 0.055, and with the best end: 0.032
```

`EVERY=4 python quantise.py imagenette2-320 resnet18` and `mobilenet_v2`
```
resnet18, 982 test pictures
32 bits                             46.8 MB   79.1 % right   29.6 ms
8 bits, from min to max, one scale  11.8 MB   79.0 % right   12.2 ms
8 bits, from min to max             11.9 MB   79.9 % right   12.6 ms
8 bits, entropy                     11.9 MB   79.8 % right   11.6 ms
mobilenet_v2, 982 test pictures
32 bits                             14.2 MB   79.6 % right    7.9 ms
8 bits, from min to max, one scale   3.8 MB   79.4 % right    5.2 ms
8 bits, from min to max              4.0 MB   80.0 % right    4.2 ms
8 bits, entropy                      4.0 MB   79.4 % right    4.2 ms
```

`python qat.py`
```
597 test digits, the average of five networks
 32 bits:  98.2 % right
  8 bits:  98.1 % right, and with practice  98.5 %
  4 bits:  97.6 % right, and with practice  98.2 %
  3 bits:  95.1 % right, and with practice  97.7 %
  2 bits:  67.3 % right, and with practice  94.0 %
```

`python serve.py chain` and `python serve.py bus`
```
60 pictures, 0.36 MB each, 9 different cars, up to 9 at the same time
  decode     7.26 ms
  detect    18.31 ms
  track      0.20 ms
  segment   18.93 ms
  together   44.7 ms, 22 pictures per second

  1 at once: 3.1 ms, 326 per second
  4 at once: 11.8 ms, 338 per second
 16 at once: 48.4 ms, 330 per second
a taxi: one at a time       1.0 on board,    30.5 ms until the answer, the slowest 1 of 100: 78 ms
a bus that never waits      3.5 on board,    25.2 ms until the answer, the slowest 1 of 100: 79 ms
a bus that waits 5 ms       5.7 on board,    34.7 ms until the answer, the slowest 1 of 100: 102 ms
a bus that waits 200 ms    16.0 on board,    83.5 ms until the answer, the slowest 1 of 100: 132 ms
```
On two processor cores, sixteen cars in one go are not faster than one at a time. On a graphics chip, they are.

`python late.py ...` ends with
```
depth.onnx, 242 ms late, 6 metres per second: 11 of 20
depth_int8.onnx, 131 ms late, 6 metres per second: 20 of 20
```

## Things to know
- An ONNX file from PyTorch also contains notes about your code: names of files and folders. Look into it before you give it to somebody.
- Show the calibration what the network will really see. Examples without cars have cost us two of nine cars.
- After every step (export, fusion, 8 bits), test again: is it faster, and is it still right?
- Measure on the computer that will fly. Our eight-bit network is twice as fast here. On another chip, it can be very different.
- `late.py make` uses dynamic quantisation: only the big multiplications get 8 bits, and the range is measured again for every picture. So it needs no examples.
- TensorRT needs a chip from NVIDIA, and Core ML a device from Apple. That's why the code here uses ONNX Runtime. It reads the same file.

## Data and licences
- `data/map.jpg`: made from photos of the OpenDroneMap sample data (Aukerman, CC0), as in part 52.
- `data/examples/`: our training pictures. Cars and backgrounds come from two parks of the OpenDroneMap community data (Brighton Beach, Sheffield Park, BSD 2-Clause).
- Our networks `cars.pt` and `cutter.pt` are our own.
- ImageNette (fast.ai): Apache 2.0. The digits in `qat.py`: UCI, CC BY 4.0. ResNet-18 and MobileNetV2: torchvision, BSD 3-Clause. Depth Anything V2 Small: Apache 2.0. ONNX Runtime: MIT.

## Papers
- Jacob et al.: Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR 2018.
- Wu et al.: Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation. 2020.
- Bengio, Léonard, Courville: Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation. 2013.
- Nagel et al.: A White Paper on Neural Network Quantization. 2021.
- Ioffe, Szegedy: Batch Normalization. ICML 2015.
