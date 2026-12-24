# AI in Computer Vision 3: Image Types and File Formats

Code for the third video of the course. It opens a real hospital scan, saves one photo in eight ways, gives every voxel of a volume the same size, and shows four mistakes that give no error message.

## What the video covers
How many numbers we need for light and colour (bit depth, HSV, YUV, CIELAB, alpha), the everyday formats (PNG, JPEG, WebP, AVIF, HEIF, TIFF, OpenEXR, raw), pictures that are more than photos (depth, multispectral, thermal, point clouds, event cameras), medical images (CT, DICOM, Hounsfield units, windows, voxels, NIfTI, whole slides, PACS, privacy), and the way from a file to a tensor (decode, resample, normalise, patches, the first 3D layer, data loaders).

## What is in this folder
| Path | What it does |
|---|---|
| `code/formulas_in_code.py` | Every formula of the video in a few lines: brightness, one JPEG block, the grey window, the affine, normalising, and a data loader. |
| `code/read_dicom.py` | Opens a real DICOM scan, prints the tags, makes Hounsfield units, opens a window, and builds a tensor. |
| `code/save_eight_ways.py` | Saves the same photo in eight ways, and measures the size and how much came back. |
| `code/same_spacing.py` | Reads the affine of a volume, resamples it to small cubes, and shows why labels need the nearest value. |
| `code/four_mistakes.py` | Shows a real network the same cat with swapped colours and without normalising, forgets an intercept, and swaps left and right. |
| `data/cat.png`, `data/head_thick.nii.gz` | The cat photo and a small head scan. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/formulas_in_code.py
python code/read_dicom.py
python code/save_eight_ways.py
python code/same_spacing.py
python code/four_mistakes.py
```

Use your own files: `python code/read_dicom.py my_scan.dcm --level 40 --width 80`, `python code/save_eight_ways.py my_photo.png --out saved`, `python code/same_spacing.py my_scan.nii.gz --spacing 1`. Only open scans that you are allowed to use, and take the names off before you share them.

## Expected output
### `formulas_in_code.py`
```
1. Brightness:  Y = 0.299 R + 0.587 G + 0.114 B
-----------------------------------------------
orange box, in the light : Y = 124.2
orange box, in the shadow: Y = 62.1
pure green: Y = 149.7
pure blue: Y = 29.1

2. One block of the cat, squeezed like JPEG does it
---------------------------------------------------
first amounts : [ -91.4  312.7 -130.2   33.4]
table         : [16 11 10 16]
rounded       : [ -6  28 -13   2]
not zero      : 8 of 64
largest error : 12

3. Hounsfield units and the grey window
---------------------------------------
stored: 128 to 2191
HU    : -896 to 1167
grey  : 0 to 255
HU -1000 -> grey 0
HU    20 -> grey 64
HU    40 -> grey 128
HU   300 -> grey 255

4. The affine: from the address of a voxel to millimetres
---------------------------------------------------------
[[   2.     0.     0.   -79. ]
 [   0.     1.8    0.  -103.3]
 [   0.     0.     4.5  -69.6]
 [   0.     0.     0.     1. ]]
[ 21.  -13.5 -24.7   1. ]
[50. 50. 10.  1.]

5. Normalise:  z = (x / 255 - mean) / spread
--------------------------------------------
torch.Size([3, 224, 224]) torch.float32
smallest -2.05, largest 1.53
one red value of 200 becomes 1.31

6. A data set and a data loader
-------------------------------
torch.Size([16, 3, 224, 224])
7 batches
```

### `read_dicom.py`
```
(0010,0010)   Patient's Name     CompressedSamples^CT1
(0008,0060)   Modality           CT
(0028,0010)   Rows               128
(0028,0011)   Columns            128
(0028,0030)   Pixel Spacing      [0.661468, 0.661468]
(0018,0050)   Slice Thickness    5.000000
(0028,1053)   Rescale Slope      1
(0028,1052)   Rescale Intercept  -1024

stored numbers  : 128 to 2191
Hounsfield units: -896 to 1167
window          : -150 to 250, now between 0 and 1
tensor          : [1, 1, 128, 128], torch.float32
```

### `save_eight_ways.py`
```
raw numbers: 451 x 300 x 3 = 405,900 bytes

format                bytes   smaller   came back
PNG                 228,425     1.8 x   exactly
TIFF                409,196     1.0 x   exactly
JPEG, quality 90     35,042    11.6 x   39.1 dB
JPEG, quality 50     13,773    29.5 x   33.9 dB
JPEG, quality 5       3,797   106.9 x   25.3 dB
WebP, lossless      153,422     2.6 x   exactly
WebP, quality 80     16,974    23.9 x   36.7 dB
AVIF, quality 60     16,336    24.8 x   36.7 dB
```

### `same_spacing.py`
```
shape  : (80, 116, 32)
spacing: 2.00 x 1.80 x 4.49 mm
affine :
[[   2.      0.      0.    -79.  ]
 [   0.      1.8     0.   -103.32]
 [   0.      0.      4.49  -69.63]
 [   0.      0.      0.      1.  ]]

voxel [50, 50, 10] lies at x = 21.0, y = -13.5, z = -24.7 mm
that is 21.0 mm to the right of the middle

new shape with 2 mm cubes: (80, 104, 72)
voxels: 296,960 before, 599,040 after

labels                 : [1 1 3 3]
average (wrong)        : [1 1 1 1 1 2 2 3 3 3 3 3] <- a spleen that was never there
nearest value (correct): [1 1 1 1 1 1 3 3 3 3 3 3]
```

### `four_mistakes.py`
```
correct                smallest  -2.05, largest   1.53 -> Egyptian cat, 97%
1. red and blue        smallest  -2.12, largest   1.91 -> Egyptian cat, 89%
2. not normalised      smallest   0.00, largest 213.00 -> fly, 6%
3. no intercept        water is stored as 1024; without the intercept it stays 1024 instead of 0
4. left and right      same smallest and largest number: True, same picture: False

The cure: before the model starts, print the shape, the smallest and the largest number, and draw the picture.
```

File sizes depend on the version of each encoder, so yours can differ by a few bytes.

## The words of this video
| Word | Meaning |
|---|---|
| bit depth | how many bits one number has; 8 bits give 256 levels, 12 bits give 4,096 |
| lossless, lossy | every number comes back exactly; or a little is thrown away |
| DICOM tag | one paper in the parcel, with its own address, for example (0010,0010) |
| Hounsfield unit | the scale of a CT scan: water is 0, air is -1000 |
| window, level, width | the small part of the scale that gets all the greys of the screen |
| voxel spacing | the real size of one voxel in millimetres |
| affine | the small table that says where each voxel lies in the body |
| resampling | calculating a new volume with a different spacing |
| normalising | bringing the numbers into a small range around zero |

## The formulas of this video
| Formula | In words |
|---|---|
| `levels = 2^bits` | every new bit doubles the number of greys |
| `Y = 0.299 R + 0.587 G + 0.114 B` | how bright a colour looks to our eyes |
| `small = round(amount / table)` | the one step in which JPEG loses something |
| `HU = slope x stored + intercept` | from the numbers in the file to Hounsfield units |
| `grey = (HU - lower end) / width x 255` | the grey window of a doctor |
| `millimetres = affine @ [i, j, k, 1]` | from the address of a voxel to its place in the body |
| `z = (x / 255 - average) / spread` | normalising a photo for a network |
