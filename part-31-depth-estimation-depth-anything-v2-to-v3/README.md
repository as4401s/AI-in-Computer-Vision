# AI in Computer Vision 31: Monocular and Multi-View Depth Estimation: Depth Anything V2 to V3

Code for the thirty-first video of the course. One flat photo goes in, and out comes the distance to every point, and a cloud of points that you can turn around.

## What the video covers
Why one photo is not enough for real distances, depth map and disparity, scale ambiguity and shift, the loss of MiDaS, the Depth Anything encoder and the DPT decoder, why real depth labels are not clean, distillation with a teacher that learned from drawn pictures and 62 million photos without labels, depth in metres and the lens, from depth to a point cloud, Depth Anything 3 with one photo and with many photos, uses for cars, drones and robots, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/one_photo.py` | One photo in, a depth picture and a 3D point cloud (`points.ply`) out. Works with your own photo, too. |
| `code/align.py` | Scale and shift: turns the numbers of the network into metres, and measures the error with a laser. |
| `code/zoom.py` | Cut out the middle of a photo, or a picture on a wall, and see how the answer changes. |
| `code/many_views.py` | Depth Anything 3 with one photo, and with eight photos together. |
| `code/depth_model.py`, `code/photos.py` | Small helpers: the network, the photos and the laser depth. |
| `data/photos` | Five photos of the DIODE data set, with the depth of a laser scanner. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python one_photo.py                      # the desk
python one_photo.py my_photo.jpg 60      # your own photo; 60 = how wide your lens sees, in degrees
python align.py
python zoom.py
python many_views.py                     # needs three downloads, see data/README.md
```

The first run fetches the small models from Hugging Face (about 100 MB each).

## Licences (December 2026)
| Model | Licence | Here |
|---|---|---|
| Depth Anything V2 Small, and its metric versions | Apache 2.0 | run |
| Depth Anything V2 Base, Large | not for products (CC BY-NC 4.0) | explained, not run |
| Depth Anything 3 Small, Base, and the metric model | Apache 2.0 | Small is run |
| Depth Anything 3 Large, Giant, Nested | not for products (CC BY-NC 4.0) | explained, not run |

The weights are not stored in this repository.

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. A toy car and a real car
   real car: 4.0 m long, 20.0 m away -> 200 pixels wide
   toy car: 0.1 m long, 0.5 m away -> 200 pixels wide
2. Depth and disparity
   depth: [1. 2. 5.]  disparity = 1 / depth: [1.  0.5 0.2]
3. Two networks, two rulers
   network A: [9. 4. 1.] -> scale 0.10, shift 0.10 -> disparity [1.  0.5 0.2] -> depth [1. 2. 5.] m
   network B: [19.  9.  3.] -> scale 0.05, shift 0.05 -> disparity [1.  0.5 0.2] -> depth [1. 2. 5.] m
4. The loss after the best scale and shift
   mean difference: 0.033  half of it: 0.017
5. The lens: the same answer, two lenses (Depth Anything 3, metric model)
   focal length 600 pixels: 600 x 1.5 / 300 = 3 metres
   focal length 1200 pixels: 1200 x 1.5 / 300 = 6 metres
6. One pixel goes back into the room
   300 pixels right of the middle, focal length 900, depth 3.0 m -> 1 metre to the right
7. AbsRel and delta one
   errors: [0.1 0.3 0. ]  AbsRel: 0.133
   ratios: [1.1 1.3 1. ]  within 1.25: 2 of 3
```

### `one_photo.py`
```
nearest point 1.4 m, farthest point 3.5 m
chair    network 1.60 m   laser 2.20 m
toy      network 1.86 m   laser 2.28 m
flowers  network 2.63 m   laser 2.97 m
```

### `align.py`
```
desk     scale 0.0535  shift 0.216  mean error  7.9 %  within 25 %: 89.4 %
hall     scale 0.0347  shift 0.069  mean error  9.1 %  within 25 %: 96.2 %
plant    scale 0.1641  shift 0.279  mean error 11.1 %  within 25 %: 86.9 %
picture  scale 0.1013  shift 0.271  mean error  4.2 %  within 25 %: 99.5 %
lamp     scale 0.0549  shift 0.233  mean error  3.8 %  within 25 %: 98.4 %
```

### `zoom.py`
```
desk   middle of the photo: laser 2.77 m, whole photo 2.51 m, cut out 1.73 m
hall   middle of the photo: laser 8.41 m, whole photo 4.61 m, cut out 2.41 m
lamp   middle of the photo: laser 2.79 m, whole photo 2.29 m, cut out 1.12 m
plant  middle of the photo: laser 1.31 m, whole photo 1.72 m, cut out 1.35 m
the picture on the wall, laser: from 1.19 to 1.38 m
```

### `many_views.py`
```
eight photos together: 16 seconds
alone     scale of every photo: [2.1 2.4 2.3 3.1 2.7 5.3 2.  2.1]  error with one scale, in %: [18  8  6 25 13 47 24 16]
together  scale of every photo: [2.2 2.3 2.3 2.4 2.3 2.8 2.3 2.4]  error with one scale, in %: [ 8  5  6 12  7 17  5  7]
places of the camera, error in cm: [16 10  5 14 17 11  9 18]  length of the way: 6.9 m
```

## Look twice
- `align.py` uses the laser to find scale and shift. Without a laser, you need at least two points with a known distance.
- The metric model learned its metres from drawn rooms. In our photo of the desk it is about a quarter too near. In the big hall, it is almost half. Measure one distance in your own room before you trust it.
- We run the small models on five photos. This is not a benchmark. The papers test the models on hundreds of photos of every data set.
- The syllabus of the course names the NYU Depth V2 data set. We use DIODE, because its licence is clear, and because its laser is more exact.

## Reading list
- Ranftl and others, Towards Robust Monocular Depth Estimation: Mixing Datasets for Zero-Shot Cross-Dataset Transfer (MiDaS), IEEE TPAMI 2022, https://arxiv.org/abs/1907.01341
- Ranftl and others, Vision Transformers for Dense Prediction (DPT), ICCV 2021, https://arxiv.org/abs/2103.13413
- Yang and others, Depth Anything V2, NeurIPS 2024, https://arxiv.org/abs/2406.09414
- Lin and others, Depth Anything 3: Recovering the Visual Space from Any Views, 2025, https://arxiv.org/abs/2511.10647
- Vasiljevic and others, DIODE: A Dense Indoor and Outdoor DEpth Dataset, 2019, https://arxiv.org/abs/1908.00463
