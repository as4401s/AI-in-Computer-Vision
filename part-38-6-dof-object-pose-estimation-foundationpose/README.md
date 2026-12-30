# AI in Computer Vision 38: 6-DoF Object Pose Estimation and Tracking (FoundationPose)

Code for the thirty-eighth video of the course. How does a robot know exactly how a mug is turned and where its handle is, so it can pick it up?

## What the video covers
The 6-DoF pose (three numbers for the place, three for the rotation), R and t by hand, SE(3), why a rotation is hard for a network, the 6D rotation representation by hand and in Python, render-and-compare, CAD-based and model-free, the 504 guesses of FoundationPose, a small refiner and a small judge that learn only from drawings, invented things, tracking, ADD and ADD-S by hand and in Python, a robot that takes a mug, a warehouse, and where it fails.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/pose.py` | Rotations: six numbers become a rotation, axis and angle, and the 504 guesses. |
| `code/render.py` | A tiny program that draws a thing in many poses at once, from its points. |
| `code/pose_net.py` | The two networks, the refiner and the judge. Prints the shape after every step. |
| `code/find_pose.py` | Finds the mug in a real photo: guess, draw, compare, correct, judge. With `add` and `add_s`. |
| `code/track_pose.py` | Follows the mug through a whole film. |
| `code/test_pose.py` | Searches in 61 photos from zero and counts the right answers. |
| `code/train_pose.py` | Trains both networks with drawn pictures only. The mug is never shown. |
| `code/invent.py` | Things that do not exist: boxes, cups, tubes and handles, put together by chance. |
| `code/prepare_objects.py` | Makes the coloured points of the scanned things (they are already in `data/objects`). |
| `code/prepare_film.py` | Reads the real film from the internet, only the pictures that we need. |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. The two trained networks are in `data/out`, so you can start at once.

```
pip install -r ../../requirements.txt
python worked_examples.py
python pose_net.py
python find_pose.py                              # less than a minute
python find_pose.py 1 301 601 901 1201 1501 1801

python prepare_film.py                           # 10 to 20 minutes, about 100 MB
python track_pose.py
python test_pose.py                              # 5 to 10 minutes

python train_pose.py refiner 12000               # about 40 minutes
python train_pose.py judge 6000                  # about 30 minutes
python train_pose.py refiner 12000 scanned       # the same without the invented things
python test_pose.py _scanned
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. Turn, then move: x_camera = R x + t (in centimetres, seen from above)
   the handle:                  [6.0, 0.0, 0.0]
   after a quarter turn:        [0.0, 6.0, 0.0]
   after the move:              [20.0, 16.0, 0.0]
   pause and try, half a turn, then (10, 5): [4.0, 5.0, 0.0]
2. Six numbers become a rotation
   (3, 0, 0) and (2, 5, 0) -> [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]   volume (1 = no mirror, nothing stretched): 1.0
3. How many guesses?
   42 directions x 12 turns of the picture = 504
4. ADD and ADD-S: a square coaster, 10 cm x 10 cm, turned by a quarter
   ADD   = 10.0 cm
   ADD-S = 0.0 cm
5. Right or wrong? A tenth of the size of the mug
   12.5 cm / 10 = 1.25 cm
```

### `pose_net.py`
```
drawing and photo    (5, 6, 64, 64) = 5 guesses, 3 colours + 3 places, 64 x 64 pixels
after the encoder    (5, 64, 16, 16) the same weights for both
compared             (5, 64, 128) = 64 patches with 128 numbers
refiner              (5, 3) how far to move, (5, 3) how to turn
judge                (5, 128) -> (1, 5) one score per guess
learned numbers: refiner 1,254,534, judge 1,254,145
```

### `find_pose.py 1 301 601 901 1201 1501 1801`
```
moment 1: 504 guesses, the nearest one is wrong by 20 degrees and 15 mm
  after five rounds, 27 guesses are right within 10 degrees
  the best score, after every round: 63, 42, 26, 14, 7, 2 degrees
  the best score: wrong by 2.2 degrees and 2.1 mm, ADD 2.6 mm, ADD-S 2.1 mm   (18 s)
moment 301: 504 guesses, the nearest one is wrong by 12 degrees and 12 mm
  after five rounds, 20 guesses are right within 10 degrees
  the best score, after every round: 56, 40, 24, 9, 2, 2 degrees
  the best score: wrong by 1.6 degrees and 2.9 mm, ADD 3.0 mm, ADD-S 2.4 mm   (38 s)
moment 601: 504 guesses, the nearest one is wrong by 15 degrees and 17 mm
  after five rounds, 19 guesses are right within 10 degrees
  the best score, after every round: 165, 152, 147, 141, 144, 152 degrees
  the best score: wrong by 151.7 degrees and 21.5 mm, ADD 71.6 mm, ADD-S 9.3 mm   (82 s)
moment 901: 504 guesses, the nearest one is wrong by 17 degrees and 14 mm
  after five rounds, 18 guesses are right within 10 degrees
  the best score, after every round: 35, 7, 3, 3, 3, 5 degrees
  the best score: wrong by 4.8 degrees and 3.3 mm, ADD 4.5 mm, ADD-S 2.7 mm   (74 s)
moment 1201: 504 guesses, the nearest one is wrong by 10 degrees and 14 mm
  after five rounds, 25 guesses are right within 10 degrees
  the best score, after every round: 113, 120, 108, 99, 97, 95 degrees
  the best score: wrong by 95.2 degrees and 12.4 mm, ADD 54.5 mm, ADD-S 8.4 mm   (43 s)
moment 1501: 504 guesses, the nearest one is wrong by 7 degrees and 13 mm
  after five rounds, 2 guesses are right within 10 degrees
  the best score, after every round: 147, 166, 177, 174, 174, 174 degrees
  the best score: wrong by 174.2 degrees and 14.0 mm, ADD 72.0 mm, ADD-S 8.1 mm   (57 s)
moment 1801: 504 guesses, the nearest one is wrong by 15 degrees and 20 mm
  after five rounds, 22 guesses are right within 10 degrees
  the best score, after every round: 152, 160, 172, 174, 175, 173 degrees
  the best score: wrong by 173.3 degrees and 14.4 mm, ADD 70.0 mm, ADD-S 8.4 mm   (85 s)
```

### `track_pose.py` (the last lines)
```
366 pictures, 23 ms per picture
in the middle: degrees 4.6, mm 4.1, add 5.2, add_s 3.1   the worst picture: degrees 32.8, mm 12.6, add 22.8, add_s 6.4
ADD below a tenth of the size (12.5 mm): 95% of the pictures
```

### `test_pose.py` (the last lines)
```
61 photos: right within 10 degrees: 33, ADD below a tenth of the size: 35, in the middle 5.3 degrees and 4.3 mm
after five rounds, 21 of the 504 guesses are right within 10 degrees (the mean of all photos)
```

### `test_pose.py _scanned` (the last lines)
```
61 photos: right within 10 degrees: 2, ADD below a tenth of the size: 3, in the middle 146.6 degrees and 24.8 mm
after five rounds, 7 of the 504 guesses are right within 10 degrees (the mean of all photos)
```

### `train_pose.py` (the last lines)
The numbers in brackets are the mean of the last 250 steps. Refiner: the loss, the mistake that is left in millimetres and in degrees after one correction. Judge: the loss, the ADD of the guess that it chooses, and the ADD of the best guess, both in percent of the size.
```
judge 6000               step  6000   [0.107 7.367 6.581]
refiner 12000 scanned    step 12000   [0.149 4.826 5.594]
```

## Look twice
- These networks are tiny (1.25 million learned numbers each), they see pictures of only 64 x 64 pixels, and they learned for about one hour. The networks of FoundationPose see 160 x 160 pixels and learned from more than a million drawn pictures.
- In 33 of the 61 photos the answer is right. That is not enough for a real robot. In most of the other photos there are about 20 good guesses, but our judge chooses a wrong one: often the handle is on the wrong side, or the mug lies on its side.
- Three things helped the judge most: it learns with guesses that the refiner has corrected already, it starts with the part of the refiner that compares two pictures, and a quarter of the wrong guesses is only turned around one of the axes of the thing. So it learns to look at the handle.
- `test_pose.py` counts a guess as right if it is less than 10 degrees wrong.
- In the second film of the video (`python prepare_film.py 48 15`, then `python track_pose.py film48`) our networks fail. The camera looks from the side, and the mug stands on its head for them.
- We took the place inside of the box from the depth camera, and the box from the data set. In a real system, a detector (video 16) gives this box.
- The code and the networks of FoundationPose are under the NVIDIA Source Code License, so we do not use them here. We rebuild only the ideas.

## Sources
- Wen and others, FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects, CVPR 2024: https://arxiv.org/abs/2312.08344
- Labbé and others, MegaPose: 6D Pose Estimation of Novel Objects via Render & Compare, CoRL 2022: https://arxiv.org/abs/2212.06870
- Zhou and others, On the Continuity of Rotation Representations in Neural Networks, CVPR 2019: https://arxiv.org/abs/1812.07035
- Xiang and others, PoseCNN, with the YCB-Video data set, RSS 2018: https://arxiv.org/abs/1711.00199
