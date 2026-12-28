# AI in Computer Vision 26: Dense 2D Point Tracking and Optical Flow: RAFT to CoTracker3

Code for the twenty-sixth video of the course. We follow single points through a film: first from picture to picture, and then through the whole film, also while something hides them.

## What the video covers
Brightness constancy and the aperture problem, Lucas-Kanade by hand and in NumPy, the image pyramid, RAFT (feature encoder, correlation volume, update operator), drift, occlusion, and the networks that track any point: TAPIR and CoTracker3 with its window and its cross-track attention.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/lucas_kanade.py` | Lucas-Kanade with a pyramid in about 40 lines of NumPy, compared with OpenCV. |
| `code/raft_flow.py` | RAFT from torchvision: an arrow for every pixel, and how much every round still changes. |
| `code/point_model.py` | BootsTAPIR: give it a film and points, get their places and whether we can see them. |
| `code/drift_test.py` | The test with ten films of a robot where the truth is known: Lucas-Kanade, RAFT and BootsTAPIR. |
| `code/follow_points.py` | 48 points on a silver car. A woman walks in front of it. |
| `code/heart.py` | Points on the muscle of a beating heart, in a real MRI film. |
| `code/cotracker3_tool.py` | CoTracker3 on your own film. Shown, **not run** by us, because of its licence. |
| `code/clips.py` | Fetches the films. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python lucas_kanade.py
python raft_flow.py
python follow_points.py
python heart.py
python drift_test.py
```

- `worked_examples.py` needs no network and no film.
- RAFT is small (21 MB). BootsTAPIR is 219 MB, and `point_model.py` also fetches its three files of code.
- `drift_test.py` fetches 187 MB of films and needs about 40 minutes on two processor cores. `follow_points.py` needs about ten minutes. Their answers are already in `data/results`.

## Licences of the networks (December 2026)
| Network | Licence | Here |
|---|---|---|
| RAFT in torchvision | BSD 3-Clause | run |
| BootsTAPIR | Apache 2.0 | run |
| CoTracker3 | CC BY-NC 4.0: no commercial use | explained and shown, not run |

The weights are not stored in this repository.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
1. The brightness rule, in one row of pixels
   at one place: before 30, now 20: change -10. The slope to the right is 10 per pixel
   movement = - change / slope = 10 / 10 = 1 pixel to the right

2. The aperture problem: one long edge, seen through a small hole
   the edge moves by (3, 0): the picture in the hole shows a shift of 3 to the right
   the edge moves by (3, 4): the picture in the hole shows a shift of 3 to the right
   the edge moves by (3, -2): the picture in the hole shows a shift of 3 to the right

3. Lucas-Kanade: many pixels vote
   pixel 1 (slope to the right 10, change -20): 10 u = 20          pixel 2 (slope down 10, change -10): 10 v = 10
   pixel 3 (both slopes 10, change -30):        10 u + 10 v = 30
   the best answer for all three: u = 2, v = 1

4. The pyramid: a large movement becomes small
   1/1: 32 pixels, 1/2: 16 pixels, 1/4: 8 pixels, 1/8: 4 pixels, 1/16: 2 pixels, 1/32: 1 pixels

5. One place in the correlation volume: the same description gives a large number
   same thing     1.00
   a similar one  0.96
   another thing  0.00

6. How large is the correlation volume of RAFT? One eighth of the size, every place with every place
   960 x 520: 120 x 65 = 7,800 places, 60,840,000 pairs
   1920 x 1080: 240 x 135 = 32,400 places, 1,049,760,000 pairs

7. Pause and try: the slope is 8, the change is -24
   movement = 24 / 8 = 3 pixels

8. Drift: a small mistake in every picture
   0.1 pixel in the same direction, 100 pictures: 10 pixels
   pause and try: 0.2 pixels in every picture, 50 pictures: 10 pixels

9. How much is hidden? A window of 16 pictures, a point is hidden for 5
   16 - 5 = 11 pictures tell where it was before and where it is after

10. Question two: 40 pixels, in a picture of one eighth of the size
   40 / 8 = 5 pixels
```

### `lucas_kanade.py`
```
300 corners, movement up to 18 pixels
our answer and OpenCV: half of the corners are less than 0.003 pixels apart, 99 percent less than half a pixel
on the road, 142 corners move more than 8 pixels in a tenth of a second. How many do we find?
   with 1 size : 1
   with 2 sizes: 50
   with 4 sizes: 117
   with 5 sizes: 137
```

### `raft_flow.py`
```
RAFT has 5.3 million parameters
street: 640 x 360, 24 rounds in 2.8 seconds, the fastest pixels move 8 pixels
   after round  1:  0.17 pixels away from the last answer
   after round  2:  0.13 pixels away from the last answer
   after round  4:  0.09 pixels away from the last answer
   after round  8:  0.06 pixels away from the last answer
   after round 12:  0.04 pixels away from the last answer
   after round 24:  0.00 pixels away from the last answer
road: 640 x 360, 24 rounds in 3.7 seconds, the fastest pixels move 23 pixels
   after round  1:  1.51 pixels away from the last answer
   after round  2:  1.10 pixels away from the last answer
   after round  4:  0.66 pixels away from the last answer
   after round  8:  0.31 pixels away from the last answer
   after round 12:  0.17 pixels away from the last answer
   after round 24:  0.00 pixels away from the last answer
```

### `drift_test.py`
```
pictures later      how many points   Lucas-Kanade        RAFT  BootsTAPIR   (half of the points are closer than this, in pixels)
             1                    299            0.0         0.0         0.4
             5                    291            0.0         0.1         0.5
            10                    283            0.1         0.2         0.5
            25                    792            0.1         0.6         0.6
            50                   1282            0.1         1.0         0.9
           100                   2623            0.4         1.8         1.0
           200                   4488            3.1         4.5         1.2
all pictures: less than 4 pixels away: Lucas-Kanade 67 percent, RAFT 68, BootsTAPIR 88
after the point was hidden once: less than 4 pixels away: Lucas-Kanade 8 percent, RAFT 4, BootsTAPIR 57
BootsTAPIR says 'I can see it' or 'it is hidden' correctly in 89 percent of the pictures
```

### `follow_points.py`
```
48 points on the car, 60 pictures in 6 seconds
   0.0 s: BootsTAPIR sees 48 points; RAFT and BootsTAPIR agree (10 pixels) on 48
   0.5 s: BootsTAPIR sees 48 points; RAFT and BootsTAPIR agree (10 pixels) on 47
   1.0 s: BootsTAPIR sees 48 points; RAFT and BootsTAPIR agree (10 pixels) on 46
   1.5 s: BootsTAPIR sees 48 points; RAFT and BootsTAPIR agree (10 pixels) on 44
   2.0 s: BootsTAPIR sees 48 points; RAFT and BootsTAPIR agree (10 pixels) on 43
   2.5 s: BootsTAPIR sees 48 points; RAFT and BootsTAPIR agree (10 pixels) on 41
   3.0 s: BootsTAPIR sees 16 points; RAFT and BootsTAPIR agree (10 pixels) on 19
   3.5 s: BootsTAPIR sees  5 points; RAFT and BootsTAPIR agree (10 pixels) on  0
   4.0 s: BootsTAPIR sees 23 points; RAFT and BootsTAPIR agree (10 pixels) on  0
   4.5 s: BootsTAPIR sees 33 points; RAFT and BootsTAPIR agree (10 pixels) on  0
   5.0 s: BootsTAPIR sees 33 points; RAFT and BootsTAPIR agree (10 pixels) on  0
   5.5 s: BootsTAPIR sees 33 points; RAFT and BootsTAPIR agree (10 pixels) on  0
```

### `heart.py`
```
100 pictures, 9 beats, 12 percent of the points can be seen
the area gets smaller, beat by beat: 20 percent, 24 percent, 26 percent, 24 percent, 22 percent, 21 percent, 23 percent, 30 percent, 27 percent
in the middle: 24 percent
```

## Look twice
- "The truth is known" is only possible for films that a computer has drawn, or that people have labelled. The ten robot films are drawn by a simulator. They are smooth and simple, and a real street is harder.
- The robot films are only 256 x 256 pixels large. RAFT was made for larger pictures, so this test is hard for it. It is not a ranking of the networks.
- Nobody knows the truth on our street film. We only see that the points of BootsTAPIR are back on the silver car after the woman, and that the points of RAFT are not.
- RAFT finds the arrows between two pictures, and it is very good at that. The mistake is ours: we add up hundreds of arrows.
- In film 0 of the robot test, BootsTAPIR puts two points on the wrong white finger, because both fingers look almost the same. It also says that it can't see them there.
- `heart.py` is an exercise and no medical measurement. BootsTAPIR learned from everyday films. It marks most points of the heart as "not sure", and the ring gets less small than the bright blood inside of it.

## Reading list
- Lucas and Kanade, An Iterative Image Registration Technique with an Application to Stereo Vision, IJCAI 1981
- Horn and Schunck, Determining Optical Flow, Artificial Intelligence 1981
- Teed and Deng, RAFT: Recurrent All-Pairs Field Transforms for Optical Flow, ECCV 2020, https://arxiv.org/abs/2003.12039
- Doersch and others, TAP-Vid: A Benchmark for Tracking Any Point in a Video, 2022, https://arxiv.org/abs/2211.03726
- Doersch and others, TAPIR: Tracking Any Point with per-frame Initialization and temporal Refinement, ICCV 2023, https://arxiv.org/abs/2306.08637
- Doersch and others, BootsTAP: Bootstrapped Training for Tracking-Any-Point, 2024, https://arxiv.org/abs/2402.00847
- Karaev and others, CoTracker3: Simpler and Better Point Tracking by Pseudo-Labelling Real Videos, 2024, https://arxiv.org/abs/2410.11831
