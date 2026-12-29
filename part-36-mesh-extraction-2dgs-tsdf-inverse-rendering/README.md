# AI in Computer Vision 36: From Gaussian Splats to a Mesh, 2DGS and TSDF

Code for the thirty-sixth video of the course. How do you turn a splat scene into a solid surface that a game engine or a robot simulator can use?

## What the video covers
Why the blobs of 3D Gaussian Splatting make a bumpy surface, surfels and 2D Gaussian Splatting (2DGS), the exact depth of a coin, depth-normal consistency, the truncated signed distance field (TSDF), marching cubes, Open3D, a mesh of a real office, SuGaR and Gaussian Opacity Fields, albedo, roughness and metallic, inverse rendering and a new lamp, uses for robots, medicine and a warehouse, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/fuse.py` | Depth pictures become one mesh: TSDF fusion and marching cubes with Open3D. |
| `code/train_flat.py` | Presses the blobs of [part 34](../part-34-train-3d-gaussian-splatting-gsplat-viser) flat, with the two rules of 2DGS. |
| `code/mesh_of_blobs.py` | A mesh from the thick blobs and a mesh from the flat blobs, and how far they are away from the depth camera. |
| `code/relight.py` | Inverse rendering of one vase: albedo, roughness and light from 24 pictures, then a new lamp. |
| `code/bone.py` | Marching cubes on a CT scan. |

## How to run
Use a laptop or desktop with Python 3.10 to 3.12, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
pip install open3d==0.19.0
python worked_examples.py
python relight.py             # less than a minute, needs no data
python fuse.py                # less than a minute, needs the office, see data/README.md
python train_flat.py          # needs the finished training of part 34
python mesh_of_blobs.py
python bone.py                # needs a CT scan, see data/README.md
```

We tested with Open3D 0.19.0, which has packages for Python 3.8 to 3.12. In our test, version 0.20.0 gave empty meshes with this kind of volume.

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. A flat coin, 3 metres away, tilted by 45 degrees. We look 0.1 to the right for every metre
   depth in the middle: 3.00 m
   depth of this ray:   3 / 1.1 = 2.73 m
2. Two normals must agree: 1 - (coin . depth)
   coin tilted by  0 degrees: mistake 0.0
   coin tilted by 60 degrees: mistake 0.5
   coin tilted by 90 degrees: mistake 1.0
3. TSDF: every depth picture says how far the surface is. We take the mean
   (2 + 0 + 1) / 3 = +1 centimetre
4. Marching cubes: where is the zero on an edge?
   from +1 to -3: after 0.25 of the way
   from +2 to -2: after 0.50 of the way
   a circle with radius 3 on a grid of 9 x 9: 28 short lines, radius 2.99 to 3.00
5. Albedo times light
   white cup in weak light:  0.8 x 0.5 = 0.4
   grey cup in bright light: 0.4 x 1.0 = 0.4
```

### `fuse.py`
```
240 depth pictures, voxels of 1 cm, 7 seconds
1,146,110 corners, 2,145,900 triangles
```

### `fuse.py 240 0.03`
```
240 depth pictures, voxels of 3 cm, 2 seconds
89,801 corners, 171,188 triangles
```

### `relight.py`
```
step    0   albedo wrong by 0.277   lamp wrong by  62.0 degrees   roughness 0.62
step   10   albedo wrong by 0.328   lamp wrong by  49.1 degrees   roughness 0.64
step   30   albedo wrong by 0.337   lamp wrong by  43.5 degrees   roughness 0.69
step   60   albedo wrong by 0.323   lamp wrong by  40.9 degrees   roughness 0.73
step  120   albedo wrong by 0.316   lamp wrong by  37.7 degrees   roughness 0.73
step  250   albedo wrong by 0.296   lamp wrong by  26.3 degrees   roughness 0.59
step  500   albedo wrong by 0.141   lamp wrong by   0.9 degrees   roughness 0.33
step 1000   albedo wrong by 0.071   lamp wrong by   0.3 degrees   roughness 0.34
the truth:  lamp [0.68 0.5  0.54], roughness 0.35, strength 0.85
found:      lamp [0.67 0.5  0.55], roughness 0.34, strength 0.73
mean mistake of the mean photo as a colour: 0.395, of the albedo that we found: 0.071
```

### `train_flat.py`
```
thick blobs: hidden photos PSNR 22.2
step    0      1 s   smallest size 2.415   mistake between the normals 0.537
step  250    506 s   smallest size 1.089   mistake between the normals 0.413
step  500    750 s   smallest size 0.558   mistake between the normals 0.254
step  750    983 s   smallest size 0.344   mistake between the normals 0.218
step 1000   1197 s   smallest size 0.234   mistake between the normals 0.200
step 1250   1391 s   smallest size 0.169   mistake between the normals 0.171
step 1500   1618 s   smallest size 0.128   mistake between the normals 0.165
flat blobs: hidden photos PSNR 22.6
```

### `mesh_of_blobs.py`
```
cameras: 1.3 cm away from the true path
the desk: middle [-1.04 -0.1   0.69]
depth camera: the free part of the desk is 0.4 mm away from a flat plane
thick blobs: 1,039,487 triangles, the free part of the desk is 9.4 mm away from a flat plane
             the whole desk with its things: 3.0 cm away from the depth camera
flat  blobs: 1,060,138 triangles, the free part of the desk is 3.4 mm away from a flat plane
             the whole desk with its things: 2.7 cm away from the depth camera
```

### `bone.py`
```
CT scan: 236 x 236 x 190 places
287,387 corners, 579,956 triangles
```

## Look twice
- 2DGS uses its own rasteriser for flat disks. We keep the small rasteriser of part 34 and use the two most important rules: the smallest size goes to zero, and the normals must agree with the depth.
- The mesh of the depth camera is our measuring stick, but it is not perfect either.
- The flat blobs make the desk smoother, but the black, shiny screen on the left gets a hole. And with all things on the desk, the mean distance to the depth camera changes only a little: 3.0 and 2.7 centimetres. A part of this comes from the cameras (1.3 centimetres).
- `train_flat.py` ran beside other programs, so the seconds above are too long.
- The vase is drawn by the computer, with one lamp and a simple light from everywhere. A real photo is much harder.
- The numbers of the 2DGS paper (Table 3, DTU data set, 15 scans) come from one large graphics card.
- The CT example is a teaching example, not a medical tool.

## Reading list
- Huang and others, 2D Gaussian Splatting for Geometrically Accurate Radiance Fields, SIGGRAPH 2024, https://arxiv.org/abs/2403.17888
- Guedon and Lepetit, SuGaR: Surface-Aligned Gaussian Splatting, CVPR 2024, https://arxiv.org/abs/2311.12775
- Yu and others, Gaussian Opacity Fields, SIGGRAPH Asia 2024, https://arxiv.org/abs/2404.10772
- Lorensen and Cline, Marching Cubes, SIGGRAPH 1987, https://doi.org/10.1145/37401.37422
- Open3D, https://github.com/isl-org/Open3D (MIT License)
