# AI in Computer Vision 3: Image Types and File Formats

Code for the third video of the course. It reproduces every number worked by hand in the video, reads a real DICOM file and a NIfTI volume the way a model pipeline does, and compares the same photo saved in six file formats.

## What the video covers
What an image file really holds and how it becomes the tensor a network reads. Pixels, bit depth, channels and colour spaces; lossy and lossless formats (JPEG, PNG, WebP, AVIF and HEIF, TIFF, OpenEXR); raw sensor files, depth images, thermal and multispectral pictures, point clouds and event streams; DICOM (the hierarchy, tags, rescale slope and intercept, Hounsfield units, window level and width, multi-frame images, de-identification and the web services around it); NIfTI and its affine matrix, voxel spacing and orientation; whole-slide pyramids; and the steps from file to tensor (shape, normalisation, resampling, patches, storage and data loaders). The pipeline (file, decode, resample, normalise, tensor) and the first 3D convolution layer are drawn block by block with the shape after each block.

## What is in this folder
| Path | What it holds |
|---|---|
| `code/worked_examples.py` | Every number worked by hand in the video: first image, bit depth, colour spaces, JPEG blocks, 16-bit floats, Hounsfield units, windows, voxel spacing, the affine matrix, normalisation, tensor shapes, the first 3D layer, whole-slide pyramids, points, depth and events. Needs only NumPy. |
| `code/ct_phantom.py` | A small simulated CT slice (and a stack of slices) built from ellipses, in Hounsfield units. A simulation, not a real scan. Needs only NumPy. |
| `code/compare_formats.py` | Saves the sample photo as PNG, TIFF, JPEG, WebP, AVIF and HEIF and prints size and quality; then squeezes a simulated scan into 8 bits to show what is lost. NumPy, Pillow, scikit-image; pillow-heif for HEIF. |
| `code/dicom_to_tensor.py` | Reads a DICOM file (pydicom's small test file or your own), prints the hierarchy and the tags that matter, converts stored numbers to Hounsfield units, applies windows, builds the tensor and shows a simple de-identification step. NumPy and pydicom; PyTorch optional. |
| `code/nifti_resample.py` | Reads a NIfTI volume, prints the header and affine, reorients to RAS, resamples to 1 mm voxels, builds a [1, D, H, W] tensor and counts the parameters of the first 3D convolution. NumPy, nibabel, SciPy; PyTorch optional. |
| `data/phantom_volume.nii.gz` | A simulated CT volume (64 x 64 x 24 voxels, 3 x 3 x 5 mm) written by `nifti_resample.py`. Simulated, see `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/ct_phantom.py
python code/compare_formats.py
python code/dicom_to_tensor.py
python code/nifti_resample.py
```

Use your own data: `python code/dicom_to_tensor.py --file my_slice.dcm` and `python code/nifti_resample.py --file my_volume.nii.gz`. Only open files you are allowed to use, and remove names and IDs before you share any scan.

Change one number at a time (a bit depth, a window level, the voxel spacing, the JPEG quality) and run again to see what happens.

## Expected output
Versions used for this output (2 December 2026): Python 3.13, NumPy 2.5.3, pydicom 3.0.2, nibabel 5.5.0, Pillow 13.0.0, pillow-heif 1.9.0, scikit-image 0.26.0, SciPy 1.18.1, PyTorch 2.15. File sizes in `compare_formats.py` depend on the version of each encoder, so your numbers can differ; the order of the sizes stays the same.

### `worked_examples.py`
```
1. The first digital image
   1957: 176 x 176 = 30,976 pixels
   a 4,000 x 3,000 sensor: 12,000,000 pixels = 387 times as many

2. Bit depth
    8 bits -> 2^8 = 256 grey levels
   10 bits -> 2^10 = 1,024 grey levels
   12 bits -> 2^12 = 4,096 grey levels
   16 bits -> 2^16 = 65,536 grey levels
   a 1,920 x 1,080 colour picture at 8 bits: 6,220,800 bytes before compression
   a 512 x 512 scan slice at 16 bits: 524,288 bytes before compression
   12 bits into 8 bits: 4,096 / 256 = 16 neighbouring values become one
   for example the 12-bit values 992 to 1007 all become the 8-bit value 62 (divide by 16 and drop the remainder)

3. Channels and colour spaces
   pixel (R, G, B) = (200, 100, 50)
   grey = 0.299 x 200 + 0.587 x 100 + 0.114 x 50 = 59.8 + 58.7 + 5.7 = 124.2 -> 124
   HSV: hue 20 degrees, saturation 0.75, value 0.784
   CIELAB: L 53.6, a 36.3, b 45.4
   a colour picture with transparency (RGBA) holds 4 numbers per pixel; a grey picture holds 1

4. Lossy compression: JPEG works on blocks of 8 x 8
   a 1,920 x 1,080 picture holds 240 x 135 = 32,400 blocks of 64 numbers
   a flat block of 200s becomes 72s after the shift; its DCT has 1 non-zero number out of 64
   that one number (the average, called DC) is 576; with a step of 16 it is stored as 36

5. A 16-bit floating-point number
   largest value: 65,504; smallest step near 1.0: 0.000977
   16 bits can name 65,536 different values
   0.18 stored in 16 bits becomes 0.180054 (a tiny rounding)

6. Hounsfield units
   HU = slope x stored + intercept, with slope 1 and intercept -1024 (from CT_small.dcm)
   stored  1024 ->       0 HU  (water)
   stored    24 ->   -1000 HU  (air)
   stored   128 ->    -896 HU  (smallest stored value in the file)
   stored  2191 ->    1167 HU  (largest stored value in the file)
   forget the intercept and water (stored 1024) would read 1024 HU, which is the range of bone

7. Window level and width
   soft tissue window: level 50, width 400 -> from -150 to 250 HU
    -200 HU -> grey   0.0
      40 HU -> grey 121.1
     100 HU -> grey 159.4
     300 HU -> grey 255.0
   a window of width 400 spreads 400 HU over 256 greys: 1.56 HU per grey step
   the full range of 4,000 HU over 256 greys: 15.62 HU per grey step
   lung window (level -500, width 1,500 as our demo setting): -800 HU -> grey 76.5, 40 HU -> grey 219.3

8. Voxel spacing and resampling
   volume (60, 512, 512) voxels with spacing (5.0, 0.7, 0.7) mm
   physical size = 300 x 358.4 x 358.4 mm
   resampled to 1 mm voxels: (300, 358, 358)
   voxels: 15,728,640 -> 38,449,200 (2.44 times as many); at float32 that is 153,796,800 bytes

9. The affine matrix
   voxel (100, 200, 10) -> x = 0.7 x 100 - 120 = -50, y = 0.7 x 200 - 110 = 30, z = 5 x 10 - 75 = -25 mm
   in RAS (x to the right) the point is (-50.0, 30.0, -25.0): 50 mm to the left
   in LPS (x to the left)  the same point is (50.0, -30.0, -25.0)

10. Normalisation
   red channel: (200 / 255 - 0.485) / 0.229 = (0.7843 - 0.485) / 0.229 = 1.307
   all three channels of (200, 100, 50): [1.307, -0.285, -0.933]
   scan:   -300 HU -> clip to [-150, 250] ->  -150 -> scale (x - -150) / 400 = 0.000
   scan:     40 HU -> clip to [-150, 250] ->    40 -> scale (x - -150) / 400 = 0.475
   scan:    400 HU -> clip to [-150, 250] ->   250 -> scale (x - -150) / 400 = 1.000

11. Tensor shapes
   photo file -> array [H, W, 3] = [1080, 1920, 3] of 8-bit numbers = 6,220,800 numbers, 6,220,800 bytes
   -> tensor [C, H, W] = [3, 1080, 1920] of float32 = 6,220,800 numbers, 24,883,200 bytes (4 times as many bytes)
   3D patch -> tensor [1, D, H, W] = [1, 64, 64, 64] = 262,144 numbers; a batch of 2 is [2, 1, 64, 64, 64]

12. The first layer of a 3D convolutional network
   Conv3d(in 1, out 8, kernel 3): weights = 8 x 1 x 3 x 3 x 3 = 216; biases = 8; total 224
   input patch [1, 64, 64, 64] with padding 1 -> output [8, 64, 64, 64] = 2,097,152 numbers = 8,388,608 bytes in float32
   multiply-adds: 2,097,152 outputs x 27 each = 56,623,104
   for comparison, a 2D layer Conv2d(in 3, out 16, kernel 3) has 16 x 3 x 3 x 3 + 16 = 448 parameters

13. A whole-slide pathology image
   100,000 x 80,000 = 8,000,000,000 pixels = 8 gigapixels
   at 3 bytes per pixel: 24,000,000,000 bytes = 24 GB before compression
   pyramid level 0 (shrunk  1x): 100,000 x 80,000
   pyramid level 1 (shrunk  4x): 25,000 x 20,000
   pyramid level 2 (shrunk 16x): 6,250 x 5,000
   pyramid level 3 (shrunk 64x): 1,562 x 1,250
   patches of 256 x 256 at level 0: 391 x 313 = 122,383

14. Point clouds, depth images and event streams
   one LiDAR point = x, y, z, reflectance as float32 = 4 x 4 = 16 bytes; 100,000 points = 1,600,000 bytes
   a depth image that stores millimetres in 16 bits: value 2,500 -> 2.5 m; largest value 65,535 -> 65.5 m
   an event is four numbers: x, y, time and sign (brighter or darker)
```

### `ct_phantom.py`
```
simulated CT slice: shape (256, 256), HU from -1032 to 420
this is a simulation, not a real scan
```

### `compare_formats.py`
```
1. The same photo in six formats
   raw pixels: 451 x 300 x 3 = 405,900 bytes
   format            bytes  smaller by    largest difference   PSNR
   PNG             225,801        1.8x                     0   identical
   TIFF (LZW)      439,080        0.9x                     0   identical
   JPEG q90         35,042       11.6x                    44   39.1 dB
   WebP q90         29,230       13.9x                    21   40.0 dB
   AVIF q90         35,572       11.4x                    22   42.1 dB
   HEIF q90         84,646        4.8x                    19   45.6 dB
   (WebP lossless: 153,732 bytes, 2.6x smaller)

2. A scan with thousands of grey levels
   simulated CT slice, stored with up to 4,096 levels: 329 different values are present
   16-bit PNG: 61,858 bytes, decoded back identical: True
   squeezed into 8 bits (divide by 16): 28 different values are left
   8-bit JPEG q90: 5,570 bytes; after decoding, a value can be off by up to 268 HU (the 8-bit step alone is 16 HU)
   soft tissue pixels (0 to 80 HU): 15,512; in 8 bits they use only 5 different values, in 12 bits 65
   this is a simulation, not a real scan
```

### `dicom_to_tensor.py`
```
1. File: CT_small.dcm, 39,206 bytes, pydicom 3.0.2

2. The four levels and the tags that matter
   Patient  PatientID = 1CT1
   Study    StudyInstanceUID = 1.3.6.1.4.1.5962.1.2.1.20040119072730.12322
   Series   SeriesInstanceUID = 1.3.6.1.4.1.5962.1.3.1.1.20040119072730.12322
   Instance SOPInstanceUID = 1.3.6.1.4.1.5962.1.1.1.1.1.20040119072730.12322
   (0008,0060) Modality = CT
   (0028,0010) Rows = 128
   (0028,0011) Columns = 128
   (0028,0100) Bits Allocated = 16
   (0028,0101) Bits Stored = 16
   (0028,0103) Pixel Representation = 1
   (0028,0030) Pixel Spacing = [0.661468, 0.661468]
   (0018,0050) Slice Thickness = 5.000000
   (0028,1052) Rescale Intercept = -1024
   (0028,1053) Rescale Slope = 1
   (7FE0,0010) Pixel Data = <32,768 bytes>
   pixel data = 32,768 bytes; everything else in the file = 6,438 bytes (16 percent)

3. Stored numbers to Hounsfield units: HU = slope x stored + intercept
   stored int16: 128 to 2191
   slope 1, intercept -1024 -> HU from -896 to 1167
   one example: stored 1928 -> 904 HU
   if the intercept is forgotten the same pixel reads 1928 HU
   different stored values in the slice: 1,453
   soft-tissue pixels (0 to 80 HU): 4,626, using 79 different stored values
   squeezed to 8 bits (divide by 16, drop the rest) they would use 5

4. Windows (level, width) -> grey values 0..255
   soft tissue          level    50, width   400: shows -150 to 250 HU; 23 percent black, 8 percent white
   lung (demo setting)  level  -500, width  1500: shows -1250 to 250 HU; 0 percent black, 8 percent white

5. The tensor
   clip to [-150, 250] HU, scale to 0..1, add a channel axis
   shape [1, 128, 128], dtype float32, min 0.000, max 1.000, mean 0.380
   16,384 numbers = 65,536 bytes
   as a torch tensor: shape (1, 128, 128), dtype torch.float32

6. A de-identified copy (illustration only)
   PatientName before: CompressedSamples^CT1        after: ''
   PatientID   before: 1CT1                         after: ''
   real projects follow DICOM PS3.15 and check the picture itself for burned-in text
```

### `nifti_resample.py`
```
1. File: phantom_volume.nii.gz, nibabel 5.5.0

2. The NIfTI header
   header size sizeof_hdr = 348 bytes; magic = n+1
   data starts at byte vox_offset = 352 (348 header bytes + 4 bytes that say whether extra information follows)
   shape (64, 64, 24), stored as int16
   voxel size (spacing) = (3.0, 3.0, 5.0) mm
   affine (voxel index -> millimetres):
      [   -3.00     0.00     0.00    96.00]
      [    0.00    -3.00     0.00    96.00]
      [    0.00     0.00     5.00   -60.00]
      [    0.00     0.00     0.00     1.00]
   axis codes ('L', 'P', 'S'): the array axes point towards these directions

3. Reorient to RAS (x to the right, y to the front, z to the head)
   axis codes before ('L', 'P', 'S') -> after ('R', 'A', 'S'); shape (64, 64, 24)
   the centre voxel (32, 32, 12) sits at (3.0, 3.0, 0.0) mm

4. Resample to 1 mm voxels (linear interpolation)
   zoom factors (3.0, 3.0, 5.0)
   shape (64, 64, 24) -> (192, 192, 120); voxels 98,304 -> 4,423,680 (45.0 times as many)
   float32 size 17,694,720 bytes
   new voxel size (1.0, 1.0, 1.0) mm

5. The tensor
   clip to [-150, 250] HU and scale to 0..1, then axes (x, y, z) -> [1, D, H, W]
   shape [1, 120, 192, 192], min 0.000, max 1.000

6. A patch and the first 3D convolution layer
   patch shape [1, 32, 32, 32] = 32,768 numbers
   Conv3d(1, 8, 3): 8 x 1 x 3 x 3 x 3 = 216 weights + 8 biases = 224 parameters
   PyTorch counts 224 parameters; output shape [1, 8, 32, 32, 32] = 262,144 numbers
```

## Notes
- The DICOM file is `CT_small.dcm` from the test files that ship with pydicom. It is read from the installed package and is not copied into this repository.
- The CT slice and volume in `ct_phantom.py`, `compare_formats.py` and `nifti_resample.py` are simulated. The numbers in the second half of the `compare_formats.py` output describe the simulation, not a real scan.
- TIFF with LZW compression came out larger than the raw pixels in this run. Compression results depend on the picture and the encoder settings.
- The de-identification step blanks two fields on a copy and is an illustration. Real projects follow the DICOM standard (Part 15) and also check the picture itself for burned-in text.
- A lung window of width 1,500 is a demonstration setting for the lesson, not a clinical preset.
- This course is educational content on how technology works. It is not medical advice.
