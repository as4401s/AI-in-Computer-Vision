# AI in Computer Vision 22: Medical Image Segmentation: 3D U-Net, nnU-Net and MONAI

Code for the twenty-second video of the course. We outline organs in 3D scans: with our own small 3D U-Net, with a free whole-body network, and with a box and MedSAM. And we ask how far we can trust the outline.

This folder explains technology. It is not a medical device, and nothing here is medical advice.

## What the video covers
Voxels, 3D convolutions, a 3D U-Net with shapes and parameters, training with patches, the sliding window, thick slices and resampling, class imbalance, the Dice score, the Dice loss with cross-entropy, HD95, the recipe of nnU-Net, MONAI, TotalSegmentator, the difference between two doctors, a map of the doubt, a warning light, and MedSAM.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. Needs only NumPy. |
| `code/unet3d.py` | A small U-Net that works flat or in 3D, and the shape of the maps after every step. |
| `code/hippocampus.py` | The data: 260 small MRI scans, and the MONAI transforms for training and test. |
| `code/train.py` | Trains five networks (five folds), a flat one, and one with cross-entropy only. |
| `code/evaluate.py` | Dice and HD95 on 50 new patients, five networks together, and the warning light. |
| `code/plan.py` | The planning rules of nnU-Net in a few lines. |
| `code/whole_body.py` | 104 names in one CT scan, with thick slices, and upside down. |
| `code/medsam_box.py` | One box, one outline: MedSAM on four organs. |
| `code/four_doctors.py` | 927 small spots in lungs, each outlined by four doctors. |
| `data/results/` | Pictures and stored answers. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/unet3d.py
python code/plan.py
python code/train.py
python code/evaluate.py
python code/four_doctors.py
python code/whole_body.py
python code/medsam_box.py
```

- `worked_examples.py` and `unet3d.py` work at once.
- `plan.py` and `train.py` fetch 28 MB of scans in the first run. Each network trains for 600 small steps, about six minutes on two processor cores. `train.py` must run before `evaluate.py`.
- `four_doctors.py` fetches 9 MB of outlines.
- `whole_body.py` needs one CT scan: subject `s1404` of the TotalSegmentator dataset v2.0.1 (https://zenodo.org/records/10047263), unpacked into `data/s1404`. The network (75 MB) is fetched in the first run. One test takes about six minutes on two processor cores. You can also run a single test, for example `python code/whole_body.py "upside down"`.
- `medsam_box.py` uses the same scan, and fetches 375 MB of weights in the first run.
- Everything runs on a normal processor.

## Licence of the networks
The code in this folder is our own. The whole-body network comes from the MONAI model zoo (Apache 2.0), and it was trained on the TotalSegmentator dataset. So it may have seen our scan in its training. MedSAM has the Apache 2.0 licence. The weights are not stored in this repository.

## Expected output
Times are different on every computer, and a training gives slightly different numbers on another one.

### `worked_examples.py`
```
1. A scan is a block: how many voxels, and how much memory for one single step?
   512 x 512 x 300 = 78,643,200 voxels
   32 channels, 4 bytes each: 10.1 GB
   all steps of a 3D U-Net with 32, 64, 128 and 256 channels, two on every floor, down and up: 53 GB
   one patch of 96 x 96 x 96: 884,736 voxels, 113 MB
2. Weights of one convolution from 32 to 64 channels
   flat: (3 x 3 x 32 + 1) x 64 = 18,496     block: (3 x 3 x 3 x 32 + 1) x 64 = 55,360
3. Sliding window in one direction: 200 places, window 96, half of it is shared
   the windows begin at [0, 48, 96, 104]: 4 windows, in three directions 64
4. Anisotropy: a ball of 10 mm in a scan with 0.8 mm pixels and slices of 5 mm
   12.5 pixels wide, but only 2 slices high
   a new slice in the middle between 40 and 100: 0.5 x 40 + 0.5 x 100 = 70
   the same with names, 1 = spleen and 5 = liver: (1 + 5) / 2 = 3 = left kidney, nonsense!
   so for names, always take the nearest slice
5. A lazy network: 1,000 voxels, 10 of them are tumour, and the answer is always 'no'
   right voxels 99%, Dice 0.00
6. Dice and IoU for the outline of video 21: 40 shared, 10 only in the answer, 10 only in the truth
   Dice = 2 x 40 / (50 + 50) = 0.80     IoU = 40 / 60 = 0.67
7. The loss: Dice and cross-entropy for four voxels
   Dice part: 1 - 2 x 1.5 / (1.8 + 2) = 0.21
   cross-entropy part: 0.24     together: 0.45
8. HD95: twenty distances between two outlines, in millimetres
   the largest one: 12 mm     without the worst 5 percent: 2 mm
9. Three networks look at one voxel: do they agree?
   [0.95, 0.9, 0.97]: mean 0.94, spread 0.03
   [0.9, 0.5, 0.2]: mean 0.53, spread 0.29
10. Pause and try: 20 voxels are shared, the truth has 50 voxels, the answer has 30
   Dice = 2 x 20 / (50 + 30) = 0.50
```

### `unet3d.py`
```
block of the scan   [1, 40, 56, 40]
down.0              [16, 40, 56, 40]
down.1              [32, 20, 28, 20]
down.2              [64, 10, 14, 10]
floor               [128, 5, 7, 5]
up.0                [64, 10, 14, 10]
mix.0               [64, 10, 14, 10]
up.1                [32, 20, 28, 20]
mix.1               [32, 20, 28, 20]
up.2                [16, 40, 56, 40]
mix.2               [16, 40, 56, 40]
last                [3, 40, 56, 40]
3D: 1,402,003 parameters
2D: 483,187 parameters
one 3D convolution from 32 to 64 channels: (3 x 3 x 3 x 32 + 1) x 64 = 55,360
the same one in 2D:                        (3 x 3 x 32 + 1) x 64 = 18,496
```

### `plan.py`
```
fingerprint: 260 scans, middle size [35, 50, 36], spacing [1.0, 1.0, 1.0] mm, 5.3 % of the voxels are hippocampus
plan:        spacing [1.0, 1.0, 1.0] mm, patch [40, 56, 40], 3 times half as large
published:   spacing [1, 1, 1] mm, patch [40, 56, 40], 3 times half as large (nnU-Net, table F.7)
thick slices of 5 mm: the first steps are [[1, 2, 2], [1, 2, 2], [2, 2, 2], [2, 2, 2]]
```

### `evaluate.py`
```
50 patients                 Dice front part   back part   mean     HD95
   fold0                          0.878       0.861     0.870    1.65 mm
   fold1                          0.876       0.861     0.869    1.72 mm
   fold2                          0.877       0.861     0.869    1.69 mm
   fold3                          0.876       0.860     0.868    1.64 mm
   fold4                          0.877       0.859     0.868    1.68 mm
   flat                           0.871       0.853     0.862    2.02 mm
   only_ce                        0.868       0.852     0.860    1.75 mm
   five together                  0.880       0.863     0.871    1.64 mm
agreement of the five and real Dice: rank correlation 0.14
the 10 patients with the lowest agreement: Dice 0.845, the other 40: 0.878
the worst patient: Dice 0.752, place 10 of 50 on the warning list
```

### `four_doctors.py`
```
1034 scans, 927 spots that all four doctors have outlined
Dice between two doctors: mean 0.77, middle 0.78
one spot in ten is below 0.66
```

### `whole_body.py` (a part of it)
```
voxels of 1.5 mm: 334 s, 99 of 104 names found, mean Dice 0.847
   aorta                          Dice 0.973   HD95   1.5 mm
   kidney_left                    Dice 0.967   HD95   1.5 mm
   liver                          Dice 0.961   HD95   4.2 mm
   lung_upper_lobe_left           Dice 0.987   HD95   1.5 mm
   pancreas                       Dice 0.686   HD95  13.7 mm
   portal_vein_and_splenic_vein   Dice 0.687   HD95  12.5 mm
   small_bowel                    Dice 0.417   HD95  24.7 mm
   spleen                         Dice 0.926   HD95 275.6 mm
   stomach                        Dice 0.881   HD95   8.7 mm
   ...

voxels of 3 mm: 44 s, 92 of 104 names found, mean Dice 0.482
   aorta                          Dice 0.927   HD95   4.2 mm
   kidney_left                    Dice 0.537   HD95  21.2 mm
   liver                          Dice 0.400   HD95  43.7 mm
   lung_upper_lobe_left           Dice 0.929   HD95  12.0 mm
   pancreas                       Dice 0.000   HD95   inf mm
   portal_vein_and_splenic_vein   Dice 0.000   HD95   inf mm
   small_bowel                    Dice 0.220   HD95  45.0 mm
   spleen                         Dice 0.785   HD95  12.0 mm
   stomach                        Dice 0.148   HD95 101.6 mm
   ...

slices of 6 mm: 356 s, 99 of 104 names found, mean Dice 0.832
   aorta                          Dice 0.962   HD95   1.5 mm
   kidney_left                    Dice 0.947   HD95   2.6 mm
   liver                          Dice 0.952   HD95   6.5 mm
   lung_upper_lobe_left           Dice 0.982   HD95   1.5 mm
   pancreas                       Dice 0.661   HD95  20.2 mm
   portal_vein_and_splenic_vein   Dice 0.597   HD95  22.9 mm
   small_bowel                    Dice 0.427   HD95  24.2 mm
   spleen                         Dice 0.916   HD95 281.0 mm
   stomach                        Dice 0.856   HD95   9.5 mm
   ...

6 mm, not resampled: 152 s, 86 of 104 names found, mean Dice 0.230
   aorta                          Dice 0.103   HD95  46.1 mm
   kidney_left                    Dice 0.003   HD95  64.1 mm
   liver                          Dice 0.525   HD95  60.3 mm
   lung_upper_lobe_left           Dice 0.734   HD95  31.5 mm
   pancreas                       Dice 0.218   HD95  42.5 mm
   portal_vein_and_splenic_vein   Dice 0.000   HD95   inf mm
   small_bowel                    Dice 0.089   HD95  43.1 mm
   spleen                         Dice 0.367   HD95  50.5 mm
   stomach                        Dice 0.482   HD95  44.9 mm
   ...

upside down: 309 s, 92 of 104 names found, mean Dice 0.314
   aorta                          Dice 0.284   HD95  85.3 mm
   kidney_left                    Dice 0.741   HD95 138.5 mm
   liver                          Dice 0.403   HD95  50.8 mm
   lung_upper_lobe_left           Dice 0.169   HD95  55.3 mm
   pancreas                       Dice 0.434   HD95  63.0 mm
   portal_vein_and_splenic_vein   Dice 0.000   HD95   inf mm
   small_bowel                    Dice 0.383   HD95  48.5 mm
   spleen                         Dice 0.425   HD95 286.6 mm
   stomach                        Dice 0.001   HD95  60.3 mm
   ...
```

### `medsam_box.py`
```
93,735,728 parameters
   liver           slice 239: Dice 0.866 with a tight box, 0.904 with a loose box
   spleen          slice 237: Dice 0.889 with a tight box, 0.764 with a loose box
   urinary_bladder slice 41: Dice 0.806 with a tight box, 0.751 with a loose box
   kidney_left     slice 210: Dice 0.686 with a tight box, 0.140 with a loose box
```

## Look twice
- The spleen in `whole_body.py` has a good Dice score and a very bad HD95. The reason is a small second "spleen" in the hip, 28 centimetres below the real one.
- The small bowel and the duodenum have low numbers. Here the network and the outlines of the dataset use different names for the same loops of bowel. So a low number can also mean that two sources do not agree about a name.
