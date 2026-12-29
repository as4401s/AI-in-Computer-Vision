# AI in Computer Vision 33: NeRF vs 3D Gaussian Splatting, How Both Work

Code for the thirty-third video of the course. Why can a splatting scene render in real time, when a radiance field needs hundreds of network calls per pixel?

## What the video covers
Novel view synthesis, the radiance field, NeRF with volume rendering and positional encoding, 3D Gaussian Splatting with places, sizes, quaternions, covariance, opacity and spherical harmonics, the 59 numbers of a blob, project, sort and blend, the formula with the Jacobian, alpha blending, the numbers of the paper, memory and glTF, uses for drones, robots and medicine, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand, with the two functions `project` and `blend`. Needs only NumPy. |
| `code/waves.py` | A small network learns one photo, with and without positional encoding. |
| `code/xray.py` | One CT slice from 30 X-ray pictures, with the classic formula and with soft blobs. |
| `code/cameras.py` | Photos from the drone film, and the places of the camera (COLMAP). |
| `code/mini_nerf.py` | A small NeRF, trained from zero on these photos. |

The blobs of the village are trained with the code of [part 34](../part-34-train-3d-gaussian-splatting-gsplat-viser).

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python waves.py              # some minutes, needs the film, see data/README.md
python xray.py               # some minutes
python cameras.py            # about 15 minutes, needs pycolmap
python mini_nerf.py          # about half an hour
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. the soft hill
   0 sizes away from the middle: 100 %
   1 sizes away from the middle:  61 %
   2 sizes away from the middle:  14 %
   3 sizes away from the middle:   1 %
2. the covariance of a flat spot, 2 wide and 1 high
   turned by  0 degrees: [[4.0, 0.0], [0.0, 1.0]]
   turned by 45 degrees: [[2.5, 1.5], [1.5, 2.5]]
3. one blob of 10 centimetres, seen by a camera with a focal length of 800 pixels
   4 metres away: middle [0. 0.], size 20 pixels
   8 metres away: middle [0. 0.], size 10 pixels
   a long blob, turned by 45 degrees: middle [200. 100.], table [[2006.0, 1603.0], [1603.0, 2002.0]]
4. two blobs in front of a white wall
   red (60 %) in front of blue (50 %): [0.8 0.2 0.4]
   blue (50 %) in front of red (60 %): [0.5 0.2 0.7]
   think: blob 1 of 3 gives 50.0 %
   think: blob 2 of 3 gives 25.0 %
   think: blob 3 of 3 gives 12.5 %
5. the numbers of one blob: 3 + 3 + 4 + 1 + 48 = 59
   3 million blobs with 4 bytes per number: 708 megabytes
6. a NeRF asks 64 + 192 = 256 times per pixel: 800 x 800 x 256 = 164 million questions
```

### `waves.py`
```
plain  2000 steps,  85 s, PSNR 22.0
waves  2000 steps,  84 s, PSNR 29.4
```

### `xray.py`
```
classic way, 30 X-ray pictures: PSNR 20.3
step    0      4 s   PSNR 13.1
step    5     12 s   PSNR 17.0
step   15     25 s   PSNR 17.2
step   30     42 s   PSNR 19.2
step   60     71 s   PSNR 20.4
step  120    133 s   PSNR 20.9
step  250    260 s   PSNR 21.2
step  500    489 s   PSNR 21.4
step  900    844 s   PSNR 21.6
```

### `cameras.py`
```
144 cameras, 77410 points, 16 minutes
```

### `mini_nerf.py`
```
148 thousand parameters, 126 photos to learn from
step     0      8 s   hidden photo: PSNR 13.4
step   500    411 s   hidden photo: PSNR 17.8
step  1000    692 s   hidden photo: PSNR 18.3
step  1500   1229 s   hidden photo: PSNR 18.4
step  2000   1832 s   hidden photo: PSNR 18.8
step  2500   2123 s   hidden photo: PSNR 18.9
step  3000   2420 s   hidden photo: PSNR 19.1
step  3500   2712 s   hidden photo: PSNR 19.3
step  4000   3025 s   hidden photo: PSNR 19.2
all hidden photos: PSNR 20.4
one picture with 960 x 540 pixels: 91 seconds
```

## Look twice
- Our NeRF is very small, and its training is short. The large networks of the papers give much sharper pictures. Compare the way of working, not the winner.
- The numbers of the paper (Table 1, Mip-NeRF 360 data set, August 2023) come from one large graphics card.
- The X-ray example uses one slice, and we calculate the X-ray pictures ourselves. It is a teaching example, not a medical tool.

## Reading list
- Mildenhall and others, NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis, ECCV 2020, https://arxiv.org/abs/2003.08934
- Kerbl and others, 3D Gaussian Splatting for Real-Time Radiance Field Rendering, SIGGRAPH 2023, https://arxiv.org/abs/2308.04079
- Zha and others, R2-Gaussian: Rectifying Radiative Gaussian Splatting for Tomographic Reconstruction, NeurIPS 2024, https://arxiv.org/abs/2405.20693
- Khronos Group, KHR_gaussian_splatting for glTF, https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_gaussian_splatting
