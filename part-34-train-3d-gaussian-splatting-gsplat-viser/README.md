# AI in Computer Vision 34: Training 3D Gaussian Splatting in Python

Code for the thirty-fourth video of the course. How do you turn a phone video of a room into a scene you can fly through?

## What the video covers
Choosing sharp photos, the places of the camera with COLMAP or with one pass of a network, the first blobs, the training loop (render, compare, go back, densify), a gradient and a loss by hand, differentiable rasterisation, clone, split, prune and the opacity reset, the interface of gsplat, the viewer viser, results with and without densification, training that also moves the cameras, tips for your own video, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/cameras.py` | Sharp photos, cameras and first points: with COLMAP, or with one pass of Depth Anything 3 Base (code of [part 32](../part-32-feed-forward-3d-dust3r-mast3r-vggt)). |
| `code/train.py` | The training loop with clone, split, prune and opacity reset. |
| `code/small_raster.py`, `code/fast_raster.cpp` | Our own small rasteriser. It has the same inputs and outputs as `rasterization` of gsplat, and runs on every normal processor. |
| `code/view.py` | Opens the trained scene in the browser with viser. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. The photos are described in `data/README.md`.

```
pip install -r ../../requirements.txt
python worked_examples.py
g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o fast_raster.so fast_raster.cpp      # makes the rasteriser about 20 times faster
python cameras.py office ../data/office/*.png 96
python train.py office                   # 7,000 steps, about one hour on a small computer
python view.py office                    # open the address in a browser
```

**With a CUDA graphics card:** `pip install gsplat`, and in `train.py` change one line: use `from gsplat import rasterization` instead of our own. Then the same training takes a few minutes.

**Your own video:** `python cameras.py myroom ../data/myroom.mp4 96 640`, then `python train.py myroom`.

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. the size of a first blob: its three neighbours are 2, 3 and 4 centimetres away
   root of the mean square: 3.1 centimetres
2. which way must the colour go? one pixel, one blob with an opacity of 50 percent, in front of black
   step 1: colour 0.40, picture 0.20, photo 0.50, mistake -0.30, pull -0.30
   step 2: colour 0.64, picture 0.32, photo 0.50, mistake -0.18, pull -0.18
   step 3: colour 0.78, picture 0.39, photo 0.50, mistake -0.11, pull -0.11
   step 4: colour 0.87, picture 0.44, photo 0.50, mistake -0.06, pull -0.06
3. the loss: the mean difference is 0.05, and the similarity (SSIM) is 0.8
   0.8 x 0.05 + 0.2 x (1 - 0.8) = 0.04 + 0.04 = 0.08
4. split: a blob with a size of 16 centimetres becomes two blobs with 16 / 1.6 = 10 centimetres
5. opacity reset: every blob goes down to at most 1 percent
   90.0 %  ->  1.0 %
   60.0 %  ->  1.0 %
   3.0 %  ->  1.0 %
   0.8 %  ->  0.8 %
   the photos pull the needed ones up again, the others stay below 0.5 percent and are removed
6. the number of blobs grows fast: 100 thousand blobs, and 10 percent of them are copied every time
   after 1 times: 110000
   after 2 times: 121000
   after 3 times: 133100
   after 4 times: 146410
   after 5 times: 161051
```

### `cameras.py office ../data/office/*.png 96`
```
96 sharp photos chosen, 5 seconds
96 cameras and 10683 points, 0.6 minutes
```

### `train.py office`
```
84 photos to learn from, 12 hidden, 10683 first blobs
step     1       0 s   hidden photos: PSNR 10.51    10683 blobs
step   250      10 s   hidden photos: PSNR 17.90    10683 blobs
step  1000     164 s   hidden photos: PSNR 18.65    84782 blobs
step  2000     462 s   hidden photos: PSNR 20.69   187552 blobs
step  3000    1369 s   hidden photos: PSNR 20.70   262671 blobs
step  4000    1913 s   hidden photos: PSNR 21.17   298662 blobs
step  5000    3019 s   hidden photos: PSNR 20.06   298702 blobs
step  6000    3632 s   hidden photos: PSNR 20.52   298702 blobs
step  7000    4175 s   hidden photos: PSNR 20.80   298702 blobs
all hidden photos: PSNR 22.22
```

### `train.py office 7000 fixed`
```
84 photos to learn from, 12 hidden, 10683 first blobs
step     1       0 s   hidden photos: PSNR 10.51    10683 blobs
step   250      11 s   hidden photos: PSNR 17.90    10683 blobs
step  1000      43 s   hidden photos: PSNR 19.91    10683 blobs
step  2000     174 s   hidden photos: PSNR 20.86    10683 blobs
step  3000     309 s   hidden photos: PSNR 21.19    10683 blobs
step  4000     452 s   hidden photos: PSNR 21.27    10683 blobs
step  5000     612 s   hidden photos: PSNR 21.60    10683 blobs
step  6000     850 s   hidden photos: PSNR 21.87    10683 blobs
step  7000    1025 s   hidden photos: PSNR 21.79    10683 blobs
all hidden photos: PSNR 22.01
```

### `cameras.py office1 ../data/office/*.png 48 640 onepass`
```
48 sharp photos chosen, 5 seconds
48 cameras and 92172 points, 1.7 minutes
```

### `train.py office1 2000`
```
42 photos to learn from, 6 hidden, 92172 first blobs
step     1       0 s   hidden photos: PSNR 11.84    92172 blobs
step   250      43 s   hidden photos: PSNR 14.43    97940 blobs
step  1000     930 s   hidden photos: PSNR 16.04   118096 blobs
step  2000    2382 s   hidden photos: PSNR 16.24   122524 blobs
all hidden photos: PSNR 14.37
```

### `train.py office1 2000 cameras`
```
42 photos to learn from, 6 hidden, 92172 first blobs
step     1       0 s   hidden photos: PSNR 11.84    92172 blobs
step   250     138 s   hidden photos: PSNR 14.83    98085 blobs
step  1000     453 s   hidden photos: PSNR 16.74   121219 blobs
step  2000     871 s   hidden photos: PSNR 17.23   125886 blobs
all hidden photos: PSNR 16.56
```

## Look twice
- Every eighth photo is hidden from the training. The quality (PSNR) is measured only on these photos.
- With and without densification, the PSNR of the office is almost the same (22.2 and 22.0). But look at the pictures: without it, the keys of the keyboard and other small things are missing. One number is not enough.
- While a training runs, the script prints the quality of only some hidden photos, to save time. The last line is the mean of all of them. We paused some trainings for a while, so some times are too long.
- The two trainings with cameras from one pass use 48 photos and 2,000 steps. Compare them with each other, not with the long training.
- Our rasteriser uses one colour per blob, without spherical harmonics, to keep the code short.
- The numbers for clone, split, prune and reset follow the paper, with a shorter plan: densification stops after 60 percent of the steps, and there are two opacity resets.

## Reading list
- Kerbl and others, 3D Gaussian Splatting for Real-Time Radiance Field Rendering, SIGGRAPH 2023, https://arxiv.org/abs/2308.04079
- Ye and others, gsplat: An Open-Source Library for Gaussian Splatting, JMLR 2025, https://arxiv.org/abs/2409.15715
- gsplat, https://github.com/nerfstudio-project/gsplat (Apache License 2.0)
- viser, https://github.com/viser-project/viser (Apache License 2.0)
