# AI in Computer Vision 49: How a building sorts a million parcels a day

Code for the forty-ninth video of the course. How can a building sort a million parcels a day when every parcel looks different?

We follow one parcel through the building and build the clerk who never gets tired: he reads the label, measures the box, looks for damage, tells a robot hand where to grab, and knows where his robots are.

## What the video covers
Induction, singulation, tunnel, sorter and truck, throughput and latency, Code 128 by hand, the check digit, QR code and Data Matrix, motion blur, a tunnel with six cameras, the first-pass read rate, label OCR, human in the loop, dimensioning with a depth camera, damage detection on real warehouse pictures (ARMBench), bin picking, SAM masks and inventory counting, the grasp point, Dex-Net 2.0 and GG-CNN, our own grasp network in a physics simulation, mobile robots and SLAM, the stopping distance of a forklift, the misroute rate, and what a zero in a test really tells us.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/read_label.py` | Reads every code on a parcel label, as shown in the video. |
| `code/measure_box.py` | Measures a box from a depth picture, as shown in the video, and then 300 more. |
| `code/labels.py` | Draws parcel labels with invented addresses, a barcode and a Data Matrix code. |
| `code/blur_and_cuts.py` | How much blur can a barcode reader take? And what happens when a strip of the code is missing? |
| `code/tunnel.py` | **1,000 parcels in a tunnel with six cameras.** Which labels are read, and how many does the address save? |
| `code/sam_masks.py` | SAM 2.1 cuts out every thing in a real box, and we compare it with the truth. |
| `code/bin_picking.py` | **The robot hand.** Parcels fall into a box, and a small network says where the suction cup holds. |
| `code/slam.py` | A robot drives 70 metres. Where is it? Once with the wheels alone, and once with a laser and a map. |
| `code/damage_check.py` | Is the box open? A small layer on top of a frozen eye (DINOv2). |
| `data/` | A label, a real box with its outlines, our trained network, and the saved scores. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python read_label.py
python measure_box.py
python blur_and_cuts.py
python tunnel.py 100
python bin_picking.py
python slam.py
python sam_masks.py
python damage_check.py
```

`tunnel.py` also uses the free program Tesseract, which you install with the package manager of your system. Without it, the script only counts the barcodes.

## Expected output

`worked_examples.py`
```
1. How many parcels pass in one second?
---------------------------------------
2.5 / 1.25 = 2 parcels per second, 7,200 per hour
for 50,000 parcels per hour we need 7 belts
23.1 billion parcels per year are 732 in every second

2. How much time does the computer have?
----------------------------------------
10 m / 2.5 m per second = 4 seconds

3. One letter in a Code 128 barcode is 11 steps wide
----------------------------------------------------
the W: 3 + 1 + 1 + 3 + 2 + 1 = 11

4. The check digit
------------------
right: [4, 7, 1, 2] -> 4 + 21 + 1 + 6 = 32, check digit 8
one digit is read wrong: [4, 1, 1, 2] -> 4 + 3 + 1 + 6 = 14, check digit 6

5. Blur: the speed times the time
---------------------------------
2500 mm per second * 0.0010 s = 2.50 mm
2500 mm per second * 0.0001 s = 0.25 mm
the thinnest bar is 0.5 mm wide, so 2.5 mm are 5 bars

6. Ninety-nine percent of a million
-----------------------------------
10,000 parcels need help. And one tenth of a percent is 1,000 parcels

7. Measure a box with a depth camera
------------------------------------
height: 200 - 170 = 30 cm
length: 120 * 170 / 600 = 34 cm
with the distance of the belt: 120 * 200 / 600 = 40 cm, too long

8. The robot hand
-----------------
3600 s / 6 s = 600 grabs per hour, and nine of ten hold: 540 parcels

9. How far does a forklift still go?
------------------------------------
3.0 * 0.2 + 3.0^2 / (2 * 2.0) = 0.6 + 2.25 = 2.85 m
3.0 * 1.0 + 3.0^2 / (2 * 2.0) = 3.0 + 2.25 = 5.25 m

10. Zero mistakes in 1,000 parcels
----------------------------------
if 3 of 1,000 went wrong, the chance to see none in 1,000 parcels is 5%. So we can't exclude it

11. The three questions at the end
----------------------------------
3 / 1.5 = 2 parcels per second
194 / 200 = 97% first-pass read rate
100 * 150 / 500 = 30 cm
```

`read_label.py`
```
Data Matrix WB3850356965047390
568x408 760x408 760x592 568x592
Code 128 WB3850356965047390
88x608 711x608 711x958 88x958
```

`measure_box.py`
```
true size: [400. 280. 220.] mm   measured: [403.3 284.1 221. ] mm
300 boxes, mean error of length, width, height:
   with the distance of the box:  [4.5 5.  0.8] mm
   with the distance of the belt: [45.4 30.3  0.8] mm
```

`blur_and_cuts.py`
```
across the bars  blur  0.00 mm: 60 of 60 barcodes are read (100%)
across the bars  blur  0.25 mm: 60 of 60 barcodes are read (100%)
across the bars  blur  0.50 mm: 58 of 60 barcodes are read (97%)
across the bars  blur  0.75 mm:  3 of 60 barcodes are read (5%)
across the bars  blur  1.00 mm:  0 of 60 barcodes are read (0%)
across the bars  blur  2.50 mm:  0 of 60 barcodes are read (0%)
across the bars  blur 10.00 mm:  0 of 60 barcodes are read (0%)
along the bars   blur  0.00 mm: 60 of 60 barcodes are read (100%)
along the bars   blur  0.25 mm: 60 of 60 barcodes are read (100%)
along the bars   blur  0.50 mm: 60 of 60 barcodes are read (100%)
along the bars   blur  0.75 mm: 60 of 60 barcodes are read (100%)
along the bars   blur  1.00 mm: 60 of 60 barcodes are read (100%)
along the bars   blur  2.50 mm: 60 of 60 barcodes are read (100%)
along the bars   blur 10.00 mm: 60 of 60 barcodes are read (100%)
a cut of 2 mm:  4 of 60 times, the barcode still works
a cut of 2 mm: 60 of 60 times, the QR code still works
```

`tunnel.py 1000` (about 10 minutes; the numbers of the video)
```
1 camera : 220 of 1000 labels are read at the first try (22.0%)
3 cameras: 556 of 1000 labels are read at the first try (55.6%)
5 cameras: 723 of 1000 labels are read at the first try (72.3%)
6 cameras: 941 of 1000 labels are read at the first try (94.1%)
a wrong number was read: 0 times
of the other 59 parcels, the address saves 31, 0 go to a wrong city, and 28 wait for a person
```

`bin_picking.py 250`
```
the highest point              the cup holds in   7.2% of 250 boxes
the middle of the top parcel   the cup holds in  34.0% of 250 boxes
the network                    the cup holds in 100.0% of 250 boxes
```
We trained the network twice, with other random numbers. Both of them hold in all 250 boxes. But these boxes are only simulated, and the three rules decide if the cup holds. A real box has shiny plastic, soft bags and dust.

`slam.py`
```
drive 1: 70 m. At the end, the wheels are wrong by 4.7 m, with the map by 10 cm
drive 2: 70 m. At the end, the wheels are wrong by 4.7 m, with the map by 10 cm
drive 3: 70 m. At the end, the wheels are wrong by 4.7 m, with the map by 9 cm
```

`sam_masks.py`
```
22 things are in the box, SAM paints 14 masks
12 things are found, 2 masks are only a piece of a thing
```
This is one box. In 20 other boxes of ARMBench, the same script finds 95 of 211 things. Nobody has told SAM what a thing is, so it also paints a label or the cap of a bottle.

`damage_check.py`
```
700 good products, 206 open or broken, 122 times two things
open or broken       found with 5 % false alarms: 80%   with 1 %: 72%
two things at once   found with 5 % false alarms: 37%   with 1 %: 17%
```

## Papers and sources
- Mahler and others, Dex-Net 2.0: Deep Learning to Plan Robust Grasps with Synthetic Point Clouds and Analytic Grasp Metrics, RSS 2017, https://arxiv.org/abs/1703.09312
- Morrison and others, Closing the Loop for Robotic Grasping: A Real-time, Generative Grasp Synthesis Approach (GG-CNN), RSS 2018, https://arxiv.org/abs/1804.05172
- Mitash and others, ARMBench: An Object-centric Benchmark Dataset for Robotic Manipulation, ICRA 2023, https://arxiv.org/abs/2303.16382
- Ravi and others, SAM 2: Segment Anything in Images and Videos, 2024, https://arxiv.org/abs/2408.00714
- Oquab and others, DINOv2: Learning Robust Visual Features without Supervision, 2023, https://arxiv.org/abs/2304.07193
