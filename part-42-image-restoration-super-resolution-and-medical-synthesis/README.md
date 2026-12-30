# AI in Computer Vision 42: Image Restoration, Super-Resolution and Medical Image Synthesis

Code for the forty-second video of the course. Can AI sharpen a blurry photo, clean a low-dose CT scan or make training images without inventing things that are not there?

We clean photos and a real CT scan with a small DnCNN, learn without a clean picture (Noise2Noise), make small photos four times as large, paint eight answers for one tiny picture, and rebuild an MRI scan from a quarter of its lines. And we look at what happens when a network guesses.

## What the video covers
How pictures break (blur, noise, too few pixels, JPEG), the metrics PSNR, SSIM and LPIPS, denoising with the mean, with DnCNN and with Noise2Noise, a CT scan with a quarter of the dose, super-resolution with SRCNN, ESRGAN, SwinIR and a diffusion model, inpainting, k-space, a fast MRI scan with an unrolled network and data consistency, fastMRI, hallucination, tests with the real task, and synthetic pictures for rare cases and privacy.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/breaking.py` | Breaks a good photo: blur, noise, fewer pixels, JPEG. |
| `code/metrics.py` | PSNR and SSIM, written by hand. |
| `code/denoise.py` | **The old way and the learned way:** mean, Gaussian blur, non-local means, DnCNN and Noise2Noise on the same four photos. |
| `code/dncnn.py` | DnCNN with 169,299 learned numbers, and its training: with clean photos, with noisy photos, or with CT scans. |
| `code/ct.py` | A CT scan with a quarter of the dose, before and after our network. |
| `code/super_resolution.py` | A small photo becomes four times as large: without a network, with Swin2SR, and with Real-ESRGAN. |
| `code/many_answers.py` | One picture with 8 x 8 pixels, eight large answers, and a map of where they disagree. |
| `code/kspace.py` | **The undersampled k-space toy**, and an unrolled MRI network with data consistency. |
| `code/signs.py` | The road signs: a network that has never seen an 80. |
| `code/test_photos.py`, `code/make_photos.py` | Load the test photos, and put your own photos together for a training. |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. The trained networks are in `data/out`, so you can start at once.

```
pip install -r ../../requirements.txt
python worked_examples.py
python breaking.py
python denoise.py
python ct.py
python kspace.py                # the toy
python kspace.py test           # four people that the network has never seen
python kspace.py spot           # how much of a small bright spot is left?
python signs.py test
python many_answers.py          # needs the folder of part 41 next to this one
python super_resolution.py      # loads 180 MB from Hugging Face at the first start

# train them yourself, without a graphics card
python make_photos.py my_photos
python dncnn.py clean 4000      # about 25 minutes
python dncnn.py noisy 4000
python dncnn.py ct 4000
python kspace.py train 4 2500   # about 45 minutes
python kspace.py train 8 2500
python signs.py train 1500
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. Blur: every pixel becomes the mean of itself and its two neighbours
   [0 0 9 0 0] becomes [0 3 3 3 0]
2. Too few pixels: 4 x 4 pixels become one
   16 numbers go in, and one is left: 103
3. PSNR = 10 x log(255 x 255 / the mean of the mistakes)
   mean of the mistakes 65: 65,025 / 65 = 1,000, and that is 30 decibels
   mean of the mistakes 650: 65,025 / 650 = 100, and that is 20 decibels
4. The mean cleans, because the mistakes cancel out
   the mean of the nine noisy pixels is 100
5. DnCNN looks for the noise, and we take it away
   130 - 12 = 118
6. Noise2Noise: the best answer for noisy answers is their mean
   (8 + 12 + 11 + 9) / 4 = 10
   the guess with the smallest mistake is 10
7. Super-resolution: many large pictures give the same small pixel
   the mean of [10, 10, 10, 10] is 10
   the mean of [20, 0, 0, 20] is 10
   the mean of [0, 40, 0, 0] is 10
8. Data consistency: where the scanner has measured, the measurement wins
   measured: the network says 7, the scanner says 5. We take 5
   a gap: the network says 3, the scanner says nothing. We take 3
   pause and try, first place: the network says 4, the scanner says 9. We take 9
   pause and try, second place: the network says 6, the scanner says nothing. We take 6
```

### `denoise.py`
Noise 25 of 255, the mean of the four photos: the cat, the coffee, the rocket and the painting.
```
noise 25 of 255, the mean of 4 photos
nothing          PSNR 20.4 dB   SSIM 0.48
mean of 3 x 3    PSNR 26.2 dB   SSIM 0.69
Gaussian blur    PSNR 26.9 dB   SSIM 0.74
non-local means  PSNR 26.1 dB   SSIM 0.69
DnCNN            PSNR 28.8 dB   SSIM 0.81
Noise2Noise      PSNR 28.8 dB   SSIM 0.81
```

### `ct.py`
```
quarter dose   PSNR 28.7 dB   SSIM 0.804   the difference to the full dose: 18 HU
Gaussian blur  PSNR 29.5 dB   SSIM 0.857   the difference to the full dose: 14 HU
our DnCNN      PSNR 32.0 dB   SSIM 0.882   the difference to the full dose: 12 HU
```

### `super_resolution.py`
```
cat       bicubic      PSNR 30.1 dB   SSIM 0.80   LPIPS 0.29
cat       Swin2SR      PSNR 30.6 dB   SSIM 0.83   LPIPS 0.19
cat       Real-ESRGAN  PSNR 27.1 dB   SSIM 0.74   LPIPS 0.15
...
the mean of all photos (PSNR and SSIM: more is better, LPIPS: less is better)
bicubic      PSNR 26.4 dB   SSIM 0.70   LPIPS 0.36
Swin2SR      PSNR 26.4 dB   SSIM 0.74   LPIPS 0.20
Real-ESRGAN  PSNR 24.9 dB   SSIM 0.67   LPIPS 0.19
```
The network with the judge (Real-ESRGAN) looks the sharpest, and it has the fewest decibels.

### `kspace.py test` and `kspace.py spot`
```
4 times faster: without a network 21.5 dB, the unrolled network 26.0 dB
8 times faster: without a network 19.1 dB, the unrolled network 21.2 dB

4 times faster: this much of the spot is left: 58% in the mean, 42% in the worst case
8 times faster: this much of the spot is left: 33% in the mean, 23% in the worst case
```

### `many_answers.py`
```
butterfly  1: made tiny again, the eight answers are only 3 of 255 away. But from each other, they are 7 away.
butterfly  7: made tiny again, the eight answers are only 4 of 255 away. But from each other, they are 12 away.
butterfly 11: made tiny again, the eight answers are only 2 of 255 away. But from each other, they are 9 away.
butterfly 13: made tiny again, the eight answers are only 4 of 255 away. But from each other, they are 15 away.
data/out/many_answers.png: the true photo, the tiny one, eight answers, and where they disagree (bright)
```

### `signs.py test`
```
the true sign: 30    after the sharpening we read: 30 (94 of 100), 80 (3 of 100), 50 (3 of 100)
the true sign: 50    after the sharpening we read: 50 (96 of 100), 60 (3 of 100), 30 (1 of 100)
the true sign: 60    after the sharpening we read: 60 (98 of 100), 80 (1 of 100), 50 (1 of 100)
the true sign: 100   after the sharpening we read: 100 (100 of 100)
the true sign: 80    after the sharpening we read: 60 (66 of 100), 80 (28 of 100), 50 (6 of 100)
```

These are small networks for learning. Do not use them for a diagnosis or in a car.

## Models and licences
- Swin2SR: Apache License 2.0. Real-ESRGAN: BSD 3-Clause License. LPIPS: BSD 2-Clause License. They are loaded at the first start, they are not in this folder.
- In the video, Stable Diffusion 1.5 fills the hole in the painting (CreativeML OpenRAIL-M licence, code in part 41).
- All other networks are our own.

## Papers
- Zhang, Zuo, Chen, Meng, Zhang: Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising (IEEE TIP 2017)
- Lehtinen and others: Noise2Noise: Learning Image Restoration without Clean Data (ICML 2018)
- Dong, Loy, He, Tang: Learning a Deep Convolutional Network for Image Super-Resolution (ECCV 2014)
- Wang and others: ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks (ECCV Workshops 2018)
- Liang and others: SwinIR: Image Restoration Using Swin Transformer (ICCV Workshops 2021)
- Zbontar and others: fastMRI: An Open Dataset and Benchmarks for Accelerated MRI (2018)
- Muckley and others: Results of the 2020 fastMRI Challenge for Machine Learning MR Image Reconstruction (IEEE TMI 2021)
- Johnson and others: Deep Learning Reconstruction Enables Prospectively Accelerated Clinical Knee MRI (Radiology 2023)
