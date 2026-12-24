# AI in Computer Vision 7: Computational Photography, HDR and Event Cameras

Code for the seventh video of the course. It merges five photos into one map of the real light, makes one clean photo from nine noisy ones of a real phone, builds an event camera from a quick film, turns a real street at night into a voxel grid, and trains two small networks to see a direction.

## What the video covers
Dynamic range in stops and decibels, exposure stacks, the merge of Debevec and Malik, the response curve of a camera, tone mapping, exposure fusion and ghosts, burst photography (noise, alignment, robust merge, HDR+), motion blur and the blind time between two pictures, event cameras (threshold, logarithm, the four numbers of an event), accumulation time, a simulator, voxel grids, networks for events (RVT), and a drone that has to avoid a ball.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. |
| `code/merge_exposures.py` | Five exposure times become one map of the light, and three pictures for a screen. |
| `code/burst_denoise.py` | Nine photos of a real phone in a dark room: align them and take the mean. |
| `code/simulate_events.py` | A quick film of a flying ball becomes 117,313 events. |
| `code/voxel_grid.py` | A real street at night: the events are shared between five boxes of time. |
| `code/train_direction.py` | Two small networks see sliding digits: one without the time, one with it. |
| `data/` | The photos, the burst, the film and the street. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/merge_exposures.py
python code/burst_denoise.py
python code/simulate_events.py
python code/voxel_grid.py
python code/train_direction.py
```

The pictures are saved in `data/`. `train_direction.py` needs one to two minutes.

## Expected output
### `worked_examples.py`
```
1000 to 1: 10.0 stops, 60 decibels
171000 to 1: 17.4 stops, 105 decibels
a bucket for 12,000 electrons with a noise of 6: 11.0 stops
each photo says [3.     2.     1.5625]  weights [ 3 16  0]
light 2.16
tone mapping of 0.1: 0.09
tone mapping of 1: 0.50
tone mapping of 100: 0.99
  1 photos: noise 10.0
  4 photos: noise 5.0
  9 photos: noise 3.3
100 photos: noise 1.0
difference 0 x noise: weight 1.0
difference 1 x noise: weight 0.5
difference 3 x noise: weight 0.1
blur 0.16 m, blind 0.33 m
100 -> 130: change 0.26 event
1000 -> 1300: change 0.26 event
10 -> 13: change 0.26 event
50 -> 55: change 0.10 silence
place 1.4  box 1 gets 0.6, box 2 gets 0.4
parameters 62784
```

### `merge_exposures.py`
```
51000.0
middle error 3.2 %
photo 0 alone: right for 31 % of the pixels
photo 1 alone: right for 49 % of the pixels
photo 2 alone: right for 63 % of the pixels
photo 3 alone: right for 59 % of the pixels
photo 4 alone: right for 33 % of the pixels
merged: right for 86 % of the pixels (right means: within 10 percent)
response curve: largest difference 9 %
```

### `burst_denoise.py`
```
the hand moved by 0 3
the hand moved by 0 7
the hand moved by 1 9
the hand moved by 1 9
the hand moved by 1 12
the hand moved by 1 15
the hand moved by 0 18
the hand moved by 0 20
noise: 25.0 -> 8.2
times cleaner: 3.0
```

### `simulate_events.py`
```
117313 events
in the first 100 ms: 200  in the last 100 ms: 114061
```

### `voxel_grid.py`
```
21088 events, the first four: [(951, 200, 2, 0), (983, 169, 8, 0), (110, 51, 19, 0), (811, 106, 21, 0)]
(5, 720, 1280)
sum of the grid: -322  sum of the signs: -322
```

### `train_direction.py`
```
1 box: right 77.8 %, right or exactly the opposite 100.0 %
5 boxes: right 99.9 %, right or exactly the opposite 99.9 %
```

The training uses random numbers, so your numbers can look a little different. All mistakes of the first network are exactly the opposite direction: without the time, there and back look the same.

## The formulas of this video
| Formula | In words |
|---|---|
| `stops = log2(brightest / darkest)` | how many times we can double |
| `decibels = 20 x log10(brightest / darkest)` | the same range on the scale of engineers |
| `L = sum(w x value / time) / sum(w)` | the merge: every photo gives an answer, and the trusted ones count more |
| `screen = L / (1 + L)` | a simple tone mapping: bright things are squeezed, dark things stay |
| `noise of the mean = noise / sqrt(N)` | nine photos, one third of the noise |
| `w = 1 / (1 + (difference / noise)^2)` | robust merge: a tile that does not fit counts less |
| `blur = speed x exposure time` | how far a thing moves while the shutter is open |
| `abs(log(now) - log(last)) >= C` | when a pixel of an event camera sends a message |
| `e = (x, y, t, p)` | one event: column, row, time, and brighter or darker |
| `t* = (B - 1) x (t - t first) / (t last - t first)` | the place of an event between B boxes |
| `share = 1 - abs(box - t*)` | the nearer box gets the larger part |

## The words of this video
| Word | Meaning |
|---|---|
| dynamic range | the space between the darkest and the brightest thing |
| radiance map | a picture of the real light, without any limit at white |
| tone mapping | bringing this large range back to a screen |
| ghost | a thing that moved between the photos, and appears twice |
| burst | many quick photos, one after the other |
| event | one message of one pixel: it got brighter or darker |
| polarity | the sign of an event: plus or minus |
| accumulation time | how long we collect events before we look at them |
| voxel grid | a few pictures, one for each small piece of time |
| latency | the time between a change and the answer |
