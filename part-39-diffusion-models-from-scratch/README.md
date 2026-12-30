# AI in Computer Vision 39: Diffusion Models from Scratch

Code for the thirty-ninth video of the course. How can a model that only learns to clean up noise end up painting a picture from nothing?

## What the video covers
The forward process with small numbers by hand, the noise schedule, one jump to any step, the training step in Python (which noise did we add?), from the noise back to the picture, a denoising U-Net with the timestep and attention, a small diffusion model for points on a face, DDPM and why it needs new noise, first the shape and then the details, DDIM with fifty steps, labels and classifier-free guidance, FID by hand and on our own pictures, blood cells that never were in anybody's body, a robot path from noise, where it fails, fakes, and an invisible watermark.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/diffusion.py` | The whole mathematics in a few small functions: `noisy`, `loss`, `ddpm`, `ddim`, `guided`. |
| `code/points.py` | A diffusion model for points on a smiling face. It learns in one to two minutes. |
| `code/unet.py` | The network: a small U-Net with the timestep, the label and attention. Prints the shape after every step. |
| `code/pictures.py` | Loads the open data sets (the first time from the internet). |
| `code/train_images.py` | Trains the network for digits and clothes, or for blood cells. |
| `code/paint.py` | Paints new pictures, compares DDPM and DDIM, and shows the guidance. |
| `code/quality.py` | A small FID, a school for invented pictures, and a search for copies. |
| `code/watermark.py` | Hides a weak pattern in a picture and finds it again. |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. The trained networks are in `data/out`, so you can paint at once.

```
pip install -r ../../requirements.txt
python worked_examples.py
python points.py
python unet.py
python paint.py small            # digits and clothes
python paint.py blood            # blood cells
python paint.py compare          # DDPM against DDIM
python paint.py guidance         # a little and a lot of guidance
python watermark.py

python train_images.py small 14000     # about one hour without a graphics card
python train_images.py blood 8000
python quality.py small                # 10 to 20 minutes
python quality.py blood                # 20 to 40 minutes
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. One small step of noise, for one pixel: x = sqrt(1 - beta) * x + sqrt(beta) * noise
   pixel 0.8, beta 0.02, noise 0.5: 0.99 * 0.8 + 0.14 * 0.5 = 0.86
2. The schedule: beta grows from 0.0001 to 0.02 in 1,000 steps. How much of the picture is left, and how much noise is there?
   step    1: 1.000 * picture + 0.010 * noise
   step   10: 0.999 * picture + 0.044 * noise
   step  100: 0.947 * picture + 0.321 * noise
   step  210: 0.795 * picture + 0.607 * noise
   step  300: 0.630 * picture + 0.777 * noise
   step  500: 0.280 * picture + 0.960 * noise
   step 1000: 0.006 * picture + 1.000 * noise
3. One jump to step 210: 0.8 * picture + 0.6 * noise
   pixel 0.5, noise -1: 0.8 * 0.5 + 0.6 * (-1) = -0.2
   pause and try, 0.6 * picture + 0.8 * noise, pixel 0.5, noise 1: 1.1
4. And back: if we know the noise, we know the picture: (-0.2 - 0.6 * (-1)) / 0.8 = 0.5
5. The mistake of the network: the mean of the squared differences
   noise [ 0.5 -1.   0.2], guess [ 0.4 -0.8  0.2]: squares [0.01 0.04 0.  ], mean 0.017
6. Guidance: go further in the direction of the label
   without 0.2, with the label 0.4, guidance 3: 0.2 + 3 * (0.4 - 0.2) = 0.8
   pause and try, without 0.1, with the label 0.3, guidance 2: 0.5
7. FID with only one feature: the distance of the two middles, squared, plus the difference of the two spreads, squared
   real: middle 5, spread 2; invented: middle 2, spread 1: (5 - 2)^2 + (2 - 1)^2 = 10
```

### `unet.py`
```
the noisy picture                  (1, 1, 28, 28)
the step 500 as numbers            (1, 64)
down 1                             (1, 32, 28, 28)
down 2                             (1, 64, 14, 14)
down 3                             (1, 128, 7, 7)
middle, with attention             (1, 128, 7, 7)
up 3, with the skip from down 3    (1, 64, 7, 7)
up 2, with the skip from down 2    (1, 32, 14, 14)
up 1, with the skip from down 1    (1, 32, 28, 28)
the noise, as large as the picture (1, 1, 28, 28)
learned numbers: 1,351,617
```

### `points.py` (the last lines)
```
step 7000   mistake 0.208
step 8000   mistake 0.208
mean way to the face: 0.267 at the start, 0.006 after DDPM with 1000 steps, 0.010 after DDIM with 50 steps
spread of the points: face 0.80, DDPM 0.80, without new noise 0.01
```

### `paint.py compare`
```
ddpm1000  20 pictures in   27.8 seconds
ddim50    20 pictures in    1.5 seconds
ddim10    20 pictures in    0.3 seconds
```

### `quality.py small`
```
small: the network that gives us the features names 91.8% of the real test pictures correctly
FID, small version. Real pictures against other real pictures: 0.02
  only noise: 128.6
  DDIM, 5 steps: 2.81
  DDIM, 10 steps: 0.87
  DDIM, 50 steps: 0.36
  DDIM, 50 steps, guidance 3: 0.91
school: a network that saw only 4,000 invented pictures names 87.5% of the real test pictures correctly
        a network that saw 4,000 real pictures: 89.1%
copies: the way to the nearest training picture is 8.64 for invented and 7.82 for new real pictures (in the middle)
```

### `quality.py blood`
```
blood: the network that gives us the features names 94.1% of the real test pictures correctly
FID, small version. Real pictures against other real pictures: 0.21
  only noise: 7928.3
  DDIM, 5 steps: 12.64
  DDIM, 10 steps: 8.29
  DDIM, 50 steps: 1.52
  DDIM, 50 steps, guidance 3: 9.94
school: a network that saw only 4,000 invented pictures names 90.3% of the real test pictures correctly
        a network that saw 4,000 real pictures: 92.3%
copies: the way to the nearest training picture is 10.50 for invented and 10.45 for new real pictures (in the middle)
```
Never compare these FID numbers with the numbers of a paper. The real FID uses the network Inception and at least 10,000 pictures.

### `watermark.py`
```
photo (540, 960, 3), every pixel changes by 2 of 255
without the mark:               0.1
with the mark, right key:      95.0
with the mark, wrong key:      -0.1
saved as JPEG, quality 75:     83.1
saved as JPEG, quality 30:     69.2
made small and large again:    79.6
moved by 2 pixels:             41.3
```

## Papers
- Ho, Jain and Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020, arXiv 2006.11239
- Song, Meng and Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021, arXiv 2010.02502
- Dhariwal and Nichol, *Diffusion Models Beat GANs on Image Synthesis*, NeurIPS 2021, arXiv 2105.05233
- Ho and Salimans, *Classifier-Free Diffusion Guidance*, 2022, arXiv 2207.12598
- Heusel and others, *GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium* (FID), NeurIPS 2017, arXiv 1706.08500
- Carlini and others, *Extracting Training Data from Diffusion Models*, 2023, arXiv 2301.13188
- Chi and others, *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, 2023, arXiv 2303.04137

The invented blood cells are only for learning how such a model works. They are not made for any medical use.
