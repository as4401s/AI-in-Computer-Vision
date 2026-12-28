# AI in Computer Vision 25: Multi-Object Tracking: ByteTrack, BoT-SORT and Transformer Trackers

Code for the twenty-fifth video of the course. We build a tracker from scratch: every car gets a number, and keeps it.

## What the video covers
Tracks, the Kalman filter with one step by hand, the uncertainty that grows while a car is hidden, the Mahalanobis distance and gating, association with the Hungarian algorithm, the two rounds of ByteTrack, the two additions of BoT-SORT (camera motion compensation and re-identification), track queries (TrackFormer and MOTR), and HOTA.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy and SciPy. |
| `code/kalman.py` | The Kalman filter for one box, with eight numbers. |
| `code/tracker.py` | ByteTrack, and the two additions of BoT-SORT, in about 100 lines. |
| `code/camera_motion.py` | How did the camera move? Corners on the ground tell us. |
| `code/looks.py` | The looks of a thing as 384 numbers (re-identification). |
| `code/hota.py` | HOTA from scratch: found and kept. |
| `code/small_world.py` | A drawn world with a known truth: we take the parts of the tracker away one by one. |
| `code/detect.py` | The detectors for the four films. They know nothing about numbers or time. |
| `code/follow_cars.py` | Four trackers on four real films. |
| `code/same_car.py` | The silver car comes back with a new number. Do the looks know it? |
| `code/clips.py` | Fetches the four short film clips. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python kalman.py
python hota.py
python camera_motion.py
python small_world.py
python detect.py
python follow_cars.py
python same_car.py
```

- The first five scripts need no network and no film.
- `detect.py` fetches the clips, RT-DETRv2 (80 MB) and Grounding DINO tiny (690 MB). On two processor cores, it needs about 25 minutes for all four films. Its answers are already in `data/results`, so you can also start with `follow_cars.py`.
- `follow_cars.py` and `same_car.py` fetch DINOv2 small (88 MB).

## Licence of the networks
The code in this folder is our own, written after the papers. We did not use the original code of ByteTrack or BoT-SORT. RT-DETRv2, Grounding DINO and DINOv2 have the Apache 2.0 licence. The weights are not stored in this repository.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
1. One step of the Kalman filter, by hand
   guess 110, seen 115, gain 9 / (9 + 3) = 0.75
   new place 110 + 0.75 * 5 = 113.75
   the new uncertainty: (1 - 0.75) * 9 = 2.25

2. Is this box possible? Twelve pixels, measured in steps of uncertainty
   +-  4 pixels: 12 / 4 = 3 steps, squared 9   surprising
   +- 12 pixels: 12 / 12 = 1 step , squared 1   normal
   the limit for one number is 3.84 (95 %), for the four numbers of a box it is 9.49

3. Pause and try: guess 200, seen 208, gain 0.5
   200 + 0.5 * (208 - 200) = 204

4. Two rounds, by hand (ByteTrack)
   overlaps (rows: tracks, columns: boxes)
   track 1: 0.82  0.00  0.00  0.00
   track 2: 0.00  0.75  0.00  0.00
   track 3: 0.00  0.00  0.74  0.00
   first round, the sure boxes: box 1 (score 0.9) -> track 1, box 2 (score 0.8) -> track 2
   second round, the unsure boxes: box 3 (score 0.3) -> track 3
   thrown away: box 4

5. Do they look the same? Multiply in pairs, and add (cosine similarity)
   box 1: .6 * .8 + .8 * .6 + 0 = 0.96
   box 2: 0 + .8 * .6 + 0 = 0.48

6. The cost of a pair in BoT-SORT
   overlap 0.60, look 0.96: place 0.40, half of the look 0.02   cost 0.02
   overlap 0.55, look 0.48: place 0.45, half of the look 0.26   cost 0.45
   overlap 0.05, look 0.96: place 0.95, half of the look 0.02   cost 0.95

7. The look of a track changes slowly
   0.9 * 0.60 + 0.1 * 0.80 = 0.62

8. HOTA: found and kept
   square root of 1.00 * 0.50 = 0.71
   square root of 0.81 * 1.00 = 0.90

9. A track waits for thirty pictures
   30 pictures at 30 per second: 1 second; 12 pictures: 0.4 seconds
```

### `kalman.py`
```
picture  1   guess x =   200   seen x =   213   truth  212   +-  4.2   speed   2.7   K = 0.87
picture  2   guess x =   214   seen x =   227   truth  224   +-  4.0   speed   6.8   K = 0.78
picture  3   guess x =   231   seen x =   237   truth  236   +-  3.9   speed   8.5   K = 0.77
picture  4   guess x =   244   seen x =   246   truth  248   +-  3.8   speed   8.8   K = 0.74
picture  5   guess x =   254   seen x =   260   truth  260   +-  3.8   speed   9.8   K = 0.72
picture  6   guess x =   268   seen x =   272   truth  272   +-  3.7   speed  10.4   K = 0.71
picture  7   guess x =   281   seen x =   276   truth  284   +-  3.8   speed   9.7   K = 0.68
picture  8   guess x =   287   seen x =   297   truth  296   +-  3.7   speed  10.7   K = 0.68
picture  9   guess x =   304   seen x =   307   truth  308   +-  3.9   speed  10.9   K = 0.66
picture 10   guess x =   317   seen x =   318   truth  320   +-  3.8   speed  11.1   K = 0.67
picture 11   guess x =   329   seen x =   328   truth  332   +-  3.8   speed  11.0   K = 0.67
picture 12   guess x =   340   seen x =   344   truth  344   +-  3.7   speed  11.4   K = 0.67
picture 13   guess x =   354   seen x =   358   truth  356   +-  3.7   speed  11.7   K = 0.67
picture 14   guess x =   368   not seen            truth  368   +-  6.4
picture 15   guess x =   380   not seen            truth  380   +-  8.6
picture 16   guess x =   392   not seen            truth  392   +- 10.8
picture 17   guess x =   403   not seen            truth  404   +- 12.9
picture 18   guess x =   415   not seen            truth  416   +- 14.9
picture 19   guess x =   427   seen x =   426   truth  428   +-  4.4   speed  11.6   K = 0.93
picture 20   guess x =   437   seen x =   439   truth  440   +-  3.8   speed  11.7   K = 0.69
picture 21   guess x =   450   seen x =   454   truth  452   +-  3.7   speed  12.0   K = 0.67
picture 22   guess x =   465   seen x =   467   truth  464   +-  3.5   speed  12.2   K = 0.67
picture 23   guess x =   478   seen x =   477   truth  476   +-  3.6   speed  12.1   K = 0.66
picture 24   guess x =   490   seen x =   488   truth  488   +-  3.7   speed  11.9   K = 0.65
picture 25   guess x =   500   seen x =   500   truth  500   +-  3.8   speed  11.9   K = 0.65
the next picture: a box 12 pixels further has the distance 0.1, a box 100 pixels further 132.6
```

### `hota.py`
```
one number, all the time     HOTA 1.00   found 1.00   kept 1.00   changes 0
a new number in the middle   HOTA 0.71   found 1.00   kept 0.50   changes 1
lost in the middle           HOTA 0.50   found 0.50   kept 0.50   changes 0
```

### `camera_motion.py`
```
our own movement:
 [[ 1.01   0.026 -1.696]
 [-0.026  1.01   7.445]] 
found again:
 [[ 1.01   0.026 -1.707]
 [-0.026  1.01   7.436]]
586 of 588 corners fit
```

### `small_world.py`
```
the camera stands still
   only the sure boxes    HOTA 56.0   found 56.6   kept 55.6   changed numbers  17.7
   + the unsure boxes     HOTA 65.2   found 69.9   kept 61.1   changed numbers  19.0
   + the camera           HOTA 65.2   found 69.9   kept 61.1   changed numbers  19.0
   + the looks            HOTA 67.9   found 69.4   kept 66.6   changed numbers  11.7
the camera moves
   only the sure boxes    HOTA 42.6   found 54.5   kept 33.5   changed numbers  36.6
   + the unsure boxes     HOTA 46.8   found 61.4   kept 35.8   changed numbers  35.1
   + the camera           HOTA 61.4   found 68.3   kept 55.6   changed numbers  20.5
   + the looks            HOTA 62.6   found 67.9   kept 57.9   changed numbers  16.2
```

### `detect.py`
```
street: 270 pictures, 1450 boxes with a score of 0.6 or more, 9693 with less
drone: 180 pictures, 179 boxes with a score of 0.6 or more, 389 with less
belt: 80 pictures, 61 boxes with a score of 0.6 or more, 2134 with less
highway: 168 pictures, 7 boxes with a score of 0.6 or more, 669 with less
```

### `follow_cars.py`
```
street   only the sure boxes   15 numbers,  13 for half a second or more,    0.2 ms per picture
street   ByteTrack             16 numbers,  15 for half a second or more,    0.3 ms per picture
street   with the camera       16 numbers,  15 for half a second or more,   13.5 ms per picture
street   BoT-SORT              14 numbers,  13 for half a second or more,  661.9 ms per picture
drone    only the sure boxes    3 numbers,   3 for half a second or more,    0.1 ms per picture
drone    ByteTrack              3 numbers,   3 for half a second or more,    0.1 ms per picture
drone    with the camera        2 numbers,   2 for half a second or more,   21.8 ms per picture
drone    BoT-SORT               2 numbers,   2 for half a second or more,   74.0 ms per picture
belt     only the sure boxes    6 numbers,   6 for half a second or more,    0.2 ms per picture
belt     ByteTrack              6 numbers,   6 for half a second or more,    0.2 ms per picture
belt     with the camera        6 numbers,   6 for half a second or more,   23.7 ms per picture
belt     BoT-SORT               6 numbers,   6 for half a second or more,  611.8 ms per picture
highway  only the sure boxes   24 numbers,  16 for half a second or more,    0.1 ms per picture
highway  ByteTrack             23 numbers,  16 for half a second or more,    0.2 ms per picture
highway  with the camera       23 numbers,  16 for half a second or more,   11.2 ms per picture
highway  BoT-SORT              22 numbers,  17 for half a second or more,   90.0 ms per picture
```

### `same_car.py`
```
the car after the woman (number 14) compared with the cars before her:
   number  1: 0.88
   number  2: 0.72
   number  3: 0.94
   number  4: 0.51
   number  6: 0.67
   number  7: 0.78
```

## Look twice
- The drone film has no second round for the tree: nobody sees the car for two seconds. Only the movement of the camera saves its number. The overlap after the tree is 0.22, and our limit is 0.2. So it is close.
- On the street, the silver car (number 3) goes behind a woman and comes back as number 14. Its box shrinks before it is gone, so the guess is in the wrong place. This happens with every tracker of this folder. The looks know the car (0.94), but a look only counts when the box is not far away from the guess.
- A film has no truth on its own. So we only count numbers on the real films, and we calculate HOTA only in the small world, where we know the truth.
- We use a general network for the looks. BoT-SORT uses one that was trained only to recognise people again.
- The benchmark of the papers, MOTChallenge, has a licence that does not allow commercial use (CC BY-NC-SA). We do not store or show it.

## Reading list
- Zhang and others, ByteTrack: Multi-Object Tracking by Associating Every Detection Box, ECCV 2022, https://arxiv.org/abs/2110.06864
- Aharon and others, BoT-SORT: Robust Associations Multi-Pedestrian Tracking, 2022, https://arxiv.org/abs/2206.14651
- Luiten and others, HOTA: A Higher Order Metric for Evaluating Multi-Object Tracking, IJCV 2021, https://arxiv.org/abs/2009.07736
- Meinhardt and others, TrackFormer: Multi-Object Tracking with Transformers, 2021, https://arxiv.org/abs/2101.02702
- Zeng and others, MOTR: End-to-End Multiple-Object Tracking with Transformer, 2021, https://arxiv.org/abs/2105.03247
