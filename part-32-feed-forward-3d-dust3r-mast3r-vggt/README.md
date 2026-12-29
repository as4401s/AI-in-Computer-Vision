# AI in Computer Vision 32: Feed-Forward 3D Reconstruction in Under a Second: DUSt3R, MASt3R and VGGT

Code for the thirty-second video of the course. Eight photos of a village go into a network, and the whole village comes out in 3D, in one single pass.

## What the video covers
The old way (find points, compare, throw away, adjust), the pointmap, two photos in one room, pairs for free, the lens inside a pointmap, DUSt3R with cross-attention, confidence, global alignment, MASt3R with metres and descriptions, VGGT with camera tokens, frame attention, global attention and alternating attention, a very small network of our own, a test with eight photos of a drone film, uses for robots, cars and drones, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/mini_vggt.py` | A very small network with alternating attention, trained from zero on toy rooms. Needs only NumPy and PyTorch, no download. |
| `code/one_pass.py` | Eight photos in, a village as a 3D point cloud (`village.ply`) and eight cameras out. |
| `code/viewer.py` | A small viewer: turn the village with the mouse. |
| `code/compare.py` | The old way (COLMAP) with 48 and with 8 photos, and the network with 2, 4, 8 and 16 photos. |
| `code/free_pairs.py` | Pairs of pixels from pointmaps, without comparing the photos. |
| `code/two_places.py` | A trick: photos of two places in one pass. |
| `code/village.py` | Small helpers: the photos and the network. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python mini_vggt.py                      # trains the small network, 20 to 40 minutes
python mini_vggt.py alone                # the same network, but the photos can not talk
python one_pass.py                       # needs three downloads, see data/README.md
python viewer.py                         # turn the village with the mouse, needs a screen
python compare.py                        # some minutes, needs pycolmap
python free_pairs.py                     # after compare.py
python two_places.py                     # needs the desk film of part 31
```

## Which model do we run, and why?
VGGT has 1.2 billion parameters, and its first weights are not for products. So we run Depth Anything 3 Base (135 million parameters, Apache 2.0). It works in the same way: all photos at once, layers that look at one photo and layers that look at all photos, and one pass. It gives depth, camera and lens, and `village.py` turns them into pointmaps.

## Licences (29 December 2026)
| Model | Licence | Here |
|---|---|---|
| DUSt3R, MASt3R | not for products (CC BY-NC-SA 4.0) | explained, not run |
| VGGT-1B | not for products | explained, not run |
| VGGT-1B-Commercial | own licence, products allowed, with a form | explained, not run |
| VGGT-Omega (May 2026) | FAIR Noncommercial Research License | explained, not run |
| MapAnything, Apache version | Apache 2.0 | explained, not run |
| Depth Anything 3 Small, Base | Apache 2.0 | Base is run |

The weights and the films are not stored in this repository.

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. The same cup, seen by the second camera and told as the first camera sees it
   right, down, front: [1. 0. 3.]
2. Pause and try: the tree
   right, down, front: [4. 0. 6.]
3. A pointmap knows the lens
   focal length = 200 x 4 / 1 = 800 pixels
4. DUSt3R looks at pairs. How many pairs?
     2 photos ->    1 pairs
     8 photos ->   28 pairs
    10 photos ->   45 pairs
   100 photos -> 4950 pairs
5. Is it good to be sure? Confidence x mistake, minus a small bonus, 0.2 x log(confidence)
   mistake 2.00, confidence 1 -> 2.00 - 0.00 =  2.00
   mistake 2.00, confidence 3 -> 6.00 - 0.22 =  5.78
   mistake 0.01, confidence 1 -> 0.01 - 0.00 =  0.01
   mistake 0.01, confidence 3 -> 0.03 - 0.22 = -0.19
6. How many looks? Every photo has 1000 squares
    10 photos: frame attention    10 million, global attention    100 million,  10 times as many
   100 photos: frame attention   100 million, global attention  10000 million, 100 times as many
7. The shapes for alternating attention
   frame : (10, 1000, 128)  every photo is its own group
   global: (1, 10000, 128)  one long list
```

### `mini_vggt.py`
```
parameters: 1.08 million, global attention: True
step     0   loss 1.338      0 s
step   500   loss 0.778    239 s
step  1000   loss 0.498    426 s
step  1500   loss 0.415    627 s
step  2000   loss 0.389    838 s
step  2500   loss 0.363   1047 s
step  3000   loss 0.290   1316 s
step  3500   loss 0.288   2865 s
step  4000   loss 0.226   3222 s
step  4500   loss 0.207   3881 s
step  5000   loss 0.197   4325 s
step  5500   loss 0.186   5701 s
step  5999   loss 0.195   5897 s
mean error of photo 1, 2, 3 (the room is about 3 units wide): [0.166 0.217 0.215]
```

### `mini_vggt.py alone`
```
parameters: 1.08 million, global attention: False
step     0   loss 1.341      0 s
step   500   loss 0.791    224 s
step  1000   loss 0.765    364 s
step  1500   loss 0.769    511 s
step  2000   loss 0.755    699 s
step  2500   loss 0.752   1130 s
step  3000   loss 0.770   1293 s
step  3500   loss 0.759   1445 s
step  4000   loss 0.741   1590 s
step  4500   loss 0.752   1752 s
step  5000   loss 0.736   1900 s
step  5500   loss 0.738   2047 s
step  5999   loss 0.742   2184 s
mean error of photo 1, 2, 3 (the room is about 3 units wide): [0.152 1.043 1.034]
```

### `one_pass.py`
```
135 million parameters
8 photos, one pass, 9 seconds
distance of every camera to the middle of the circle: [1.21 1.07 0.95 0.9  0.96 1.05 1.   0.86]
677376 points in data/out/village.ply
```

### `compare.py`
```
old way, 48 photos: 48 cameras found, 325 seconds
old way,  8 photos: nothing found, 14 seconds
 2 photos:   3 s, turn between the two cameras wrong by 3.5 degrees
 4 photos:   7 s, cameras wrong by 1.8 % of the circle (radius), turned by 2.0 degrees
 8 photos:  16 s, cameras wrong by 3.0 % of the circle (radius), turned by 1.5 degrees
16 photos:  31 s, cameras wrong by 1.8 % of the circle (radius), turned by 1.3 degrees
```

### `free_pairs.py`
```
old way:     184 pairs,   126 of them right (less than 4 pixels from the true line)
pointmaps:  2808 pairs,  1241 of them right (less than 4 pixels from the true line), middle error 4.7 pixels
```

### `two_places.py`
```
only the village: confidence 2.0
only the desk:    confidence 2.9
both together:    confidence 1.0 (village) and 1.0 (desk)
where the eight cameras stand, in one world:
[[ 0.   -0.   -0.  ]
 [ 0.68 -0.15  0.54]
 [ 0.28 -0.35  1.26]
 [-0.44 -0.27  1.02]
 [-0.15  0.29  0.41]
 [-0.14  0.27  0.31]
 [ 0.07  0.34  0.2 ]
 [-0.07  0.24  0.39]]
```

## Look twice
- We compare with COLMAP, not with a surveyor. COLMAP with 48 photos has its own small errors.
- One film of one church is not a benchmark. The papers test on thousands of scenes.
- The village has no metres. For metres you need one known length, the GPS of the drone, or a model with metres (MASt3R, MapAnything).
- The toy network has only seen toy rooms. Give it a real photo, and the answer is nonsense.

## Reading list
- Wang and others, DUSt3R: Geometric 3D Vision Made Easy, CVPR 2024, https://arxiv.org/abs/2312.14132
- Leroy, Cabon and Revaud, Grounding Image Matching in 3D with MASt3R, ECCV 2024, https://arxiv.org/abs/2406.09756
- Wang and others, VGGT: Visual Geometry Grounded Transformer, CVPR 2025, https://arxiv.org/abs/2503.11651
- Wang and others, VGGT-Omega, CVPR 2026, https://arxiv.org/abs/2605.15195
- Lin and others, Depth Anything 3: Recovering the Visual Space from Any Views, 2025, https://arxiv.org/abs/2511.10647
