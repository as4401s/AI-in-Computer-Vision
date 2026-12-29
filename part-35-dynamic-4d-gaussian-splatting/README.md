# AI in Computer Vision 35: Dynamic 4D Gaussian Splatting, Scenes That Move

Code for the thirty-fifth video of the course. How do you reconstruct something that moves, such as a person walking or a robot arm reaching?

## What the video covers
Why normal splats make ghosts, one set of blobs in a basic pose (the canonical space), the deformation field, 4D Gaussian Splatting with its six sheets (HexPlane) and a small network, Shape of Motion with a few shared SE(3) motions, mixing motions by hand and in Python, the four teachers of a single film, our own test with three ways, a real film of a robot, uses for robots, medicine and drones, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand, and mixing SE(3) motions on a small example. Needs only NumPy. |
| `code/motion.py` | The two ways to move blobs: `DeformationField` (six sheets and a small network) and `SharedMotions` (a few motions, every blob mixes them). |
| `code/train_4d.py` | Trains blobs on pictures of many cameras at many moments, in three ways: `still`, `planes`, `motions`. |
| `code/one_film.py` | One real film of a robot: how many shared motions do its points need? |

The rasteriser is the small one of [part 34](../part-34-train-3d-gaussian-splatting-gsplat-viser). Compile `fast_raster.cpp` there first.

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python one_film.py            # some minutes, needs the film, see data/README.md
python train_4d.py still      # about 10 minutes, data/robot_world is in this folder
python train_4d.py planes     # after still, about 20 minutes
python train_4d.py motions    # about 20 minutes
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. One scene for every moment?
   10 seconds x 30 pictures x 100 megabytes = 30 gigabytes
2. Canonical space: the basic pose plus the change
   hand:  [1.3 0.8]
   pause and try: [1.5 2. ]
3. A memory for places and times
   one table with four directions: 64 x 64 x 64 x 64 = 16,777,216 cells
   six flat sheets: 6 x 64 x 64 = 24,576 cells
   one blob asks six sheets, and multiplies: 0.8
   if one sheet says zero: 0.0
4. A few shared motions. How much do we save?
   every blob alone: 72,000,000 numbers
   ten motions: 18,000 + 400,000 = 418,000 numbers, 172 times less
5. Mix two motions: stand still, and turn by 90 degrees
   forearm              [0. 2.]   turned by 90 degrees
   elbow                [0.71 0.71]   turned by 45 degrees
   weights 0.8 and 0.2  [0.97 0.24]   turned by 14 degrees
```

### `train_4d.py still`
```
basic pose  step   500    67 s   25841 blobs  loss 0.038
basic pose  step  1000   115 s   44913 blobs  loss 0.025
basic pose  step  1500   175 s   44985 blobs  loss 0.021
basic pose  step  2000   222 s   44986 blobs  loss 0.026
basic pose  step  2500   268 s   44980 blobs  loss 0.018
basic pose  step  3000   315 s   44980 blobs  loss 0.020
basic pose  step  3500   367 s   44980 blobs  loss 0.023
basic pose  step  4000   416 s   44980 blobs  loss 0.018
still: secret cameras, PSNR 23.6, 44980 blobs, 7 minutes
```

### `train_4d.py planes`
```
motion      step     0     1 s  up to moment 39  loss 0.040
motion      step   500   404 s  up to moment 39  loss 0.024
motion      step  1000   482 s  up to moment 39  loss 0.037
motion      step  1500   577 s  up to moment 39  loss 0.026
motion      step  2000   657 s  up to moment 39  loss 0.018
motion      step  2500   739 s  up to moment 39  loss 0.022
motion      step  3000   827 s  up to moment 39  loss 0.022
motion      step  3500   913 s  up to moment 39  loss 0.015
motion      step  4000   997 s  up to moment 39  loss 0.023
motion      step  4500  1078 s  up to moment 39  loss 0.014
motion      step  5000  1164 s  up to moment 39  loss 0.013
motion      step  5500  1249 s  up to moment 39  loss 0.014
motion      step  6000  1326 s  up to moment 39  loss 0.012
motion      step  6500  1403 s  up to moment 39  loss 0.014
motion      step  7000  1487 s  up to moment 39  loss 0.014
motion      step  7500  1576 s  up to moment 39  loss 0.016
motion      step  8000  1670 s  up to moment 39  loss 0.015
planes: secret cameras, PSNR 26.1, 44980 blobs, 28 minutes
```

### `train_4d.py motions`
```
basic pose  step   500   380 s   25476 blobs  loss 0.020
basic pose  step  1000   886 s   44966 blobs  loss 0.010
basic pose  step  1500   934 s   44957 blobs  loss 0.008
basic pose  step  2000   984 s   44957 blobs  loss 0.007
basic pose  step  2500  1037 s   44957 blobs  loss 0.007
motion      step     0  1039 s  up to moment  1  loss 0.017
motion      step   500  1111 s  up to moment  7  loss 0.032
motion      step  1000  1172 s  up to moment 13  loss 0.027
motion      step  1500  1232 s  up to moment 19  loss 0.089
motion      step  2000  1290 s  up to moment 26  loss 0.058
motion      step  2500  1345 s  up to moment 32  loss 0.086
motion      step  3000  1411 s  up to moment 38  loss 0.024
motion      step  3500  1475 s  up to moment 39  loss 0.021
motion      step  4000  1542 s  up to moment 39  loss 0.016
motion      step  4500  1611 s  up to moment 39  loss 0.014
motion      step  5000  1677 s  up to moment 39  loss 0.010
motion      step  5500  1734 s  up to moment 39  loss 0.010
motion      step  6000  1796 s  up to moment 39  loss 0.016
motions: secret cameras, PSNR 30.5, 44957 blobs, 30 minutes
```

### `one_film.py`
```
386 points, 260 of them move, 48 pictures
    1 shared motions: the moving points are wrong by  4.8 centimetres
    2 shared motions: the moving points are wrong by  2.9 centimetres
    3 shared motions: the moving points are wrong by  2.1 centimetres
    4 shared motions: the moving points are wrong by  1.5 centimetres
    5 shared motions: the moving points are wrong by  1.3 centimetres
    6 shared motions: the moving points are wrong by  1.2 centimetres
    8 shared motions: the moving points are wrong by  1.0 centimetres
   10 shared motions: the moving points are wrong by  0.9 centimetres
```

## Look twice
- Our small world is drawn by the computer, so the cameras and the pictures are perfect. A real scene is harder.
- With `planes`, the walking man is missing. The basic pose is trained on all moments together, and he is never long in one place, so almost no blobs stay there for him. `motions` starts with the blobs of moment 0, where he is complete. The original 4DGS code also adds blobs while it learns to move. Our small version leaves this out.
- Other programs ran at the same time, so some of the minutes above are too long.
- The real film has one camera with an unknown lens. The depth comes from a network, so the centimetres are only roughly right. Compare the numbers with each other.
- The numbers of the 4DGS paper (Table 1, D-NeRF data set, version of July 2024) come from one large graphics card.

## Reading list
- Wu and others, 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering, CVPR 2024, https://arxiv.org/abs/2310.08528
- Wang and others, Shape of Motion: 4D Reconstruction from a Single Video, 2024, https://arxiv.org/abs/2407.13764
- Cao and Johnson, HexPlane: A Fast Representation for Dynamic Scenes, CVPR 2023, https://arxiv.org/abs/2301.09632
