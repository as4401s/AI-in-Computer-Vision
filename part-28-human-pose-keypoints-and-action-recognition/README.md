# AI in Computer Vision 28: Human Pose, Keypoints and Action Recognition

Code for the twenty-eighth video of the course. We find the joints of a body in a picture, and then we find out what the person is doing.

## What the video covers
Keypoints and heatmaps, a heatmap head on a frozen backbone (ViTPose), the soft hill that the network learns, HRNet and RTMPose, top-down and bottom-up (OpenPose), from flat points to 3D points, hands, the angle at a knee, two-stream networks, 3D filters (I3D), the two pathways of SlowFast, video transformers (TimeSformer, VideoMAE), a temporal window, a simple rule for a fall, uses, and privacy.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/clips.py` | Fetches the films from Pexels. |
| `code/pose.py` | Top-down: one network finds the people, ViTPose finds 17 points on every person. Draws stick figures on a film. |
| `code/heatmap_head.py` | We train a small heatmap head on a frozen backbone, with about 600 people, and compare it with ViTPose. |
| `code/body3d.py` | A guess for the depth of every joint, with MediaPipe. |
| `code/hands.py` | 21 points on a hand, and a rule that counts stretched fingers. |
| `code/angles.py` | The angle at the knee, the angle of the back, and a rule for a fall. |
| `code/slowfast.py` | SlowFast in about 70 lines of PyTorch. The original weights fit into it. |
| `code/actions.py` | SlowFast and Video Swin watch our films, window by window. |
| `code/videomae_tool.py` | VideoMAE for your own film. Shown, **not run** by us, because its weights do not allow commercial use. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python pose.py dancer          # or: two, four, worker, van, wave, gait, skate
python body3d.py
python hands.py
python angles.py               # needs the results of pose.py for gait, van and dancer
python actions.py
python heatmap_head.py         # needs photos of COCO, see data/README.md
```

- `worked_examples.py` needs no network and no film.
- The films are fetched when you run a script for the first time. So are the weights of the networks (between 5 and 350 MB each).

## Licences of the networks (December 2026)
| Network | Licence | Here |
|---|---|---|
| ViTPose base, simple | Apache 2.0 | run |
| RT-DETR v2, small | Apache 2.0 | run |
| DINOv2, small (the frozen backbone) | Apache 2.0 | run |
| MediaPipe pose and hands | Apache 2.0 | run |
| SlowFast 4x16 (PyTorchVideo) | Apache 2.0 | run |
| Video Swin, tiny (torchvision) | BSD 3-Clause | run |
| VideoMAE | CC BY-NC 4.0: no commercial use | shown, not run |

The weights are not stored in this repository.

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. A small heatmap: where is the elbow?
   the highest value is 0.9 in column 2, row 2

2. Back to the big picture: one square of the heatmap is four pixels wide
   column 20, row 30:  20 * 4 = 80 pixels to the right, 30 * 4 = 120 pixels down

3. A target for learning: a soft hill around the right place, with a width of 2 squares
   0 squares away: 1.00
   1 squares away: 0.88
   2 squares away: 0.61
   4 squares away: 0.14
   6 squares away: 0.01

4. Top-down or bottom-up? 10 milliseconds to find the people, 20 for every person; or 60 for the whole picture
    1 people:  top-down  30 ms   bottom-up  60 ms
    2 people:  top-down  50 ms   bottom-up  60 ms
    3 people:  top-down  70 ms   bottom-up  60 ms
   10 people:  top-down 210 ms   bottom-up  60 ms

5. Bottom-up: whose elbow is it? Every shoulder gets the elbow with the best line between them
   A-1 and B-2: 0.9 + 0.8 = 1.7    A-2 and B-1: 0.2 + 0.1 = 0.3

6. The angle of a knee from three points: hip, knee, ankle
   hip [0. 0.], knee [0. 4.], ankle [3. 4.]: 90 degrees

7. One picture hides the depth: a forearm of 30 centimetres looks only 18 centimetres long
   so its end is 24 centimetres nearer, or 24 centimetres farther away

8. SlowFast: 64 pictures of a film, two pathways
   slow: every 16th picture, 64 / 16 = 4    fast: every 2nd picture, 64 / 2 = 32, eight times as many
   but the fast pathway has only one eighth of the channels: 256 / 8 = 32

9. When does an action start? A window of 2 seconds moves on by 1 second
   sure of 'falling': [0.1 0.2 0.7 0.9 0.8 0.3 0.1]   over one half: windows 2 to 4, so from second 2 to second 6

10. How good is the answer in time? Truth: second 2 to 6. Answer: second 3 to 7
   both together 3 seconds, all together 5 seconds: 3 / 5 = 0.6

11. Pause and try, one: the brightest square is in column 10 and row 25, one square is 4 pixels wide
   10 x 4 = 40 pixels to the right, 25 x 4 = 100 pixels down

12. Pause and try, two. Truth: second 10 to 14. Answer: second 12 to 16
   both together 2 seconds, all together 6 seconds: 2 / 6 = 0.33, less than one half
```

### `pose.py (one line per film)`
```
dancer: 300 pictures, 300 stick figures, on average 0.91 sure
gait: 125 pictures, 123 stick figures, on average 0.89 sure
van: 162 pictures, 185 stick figures, on average 0.62 sure
four: 125 pictures, 504 stick figures, on average 0.84 sure
two: 200 pictures, 400 stick figures, on average 0.89 sure
worker: 100 pictures, 100 stick figures, on average 0.79 sure
skate: 88 pictures, 62 stick figures, on average 0.58 sure
```

### `heatmap_head.py`
```
345 photos; 1142 crops to learn from (with their mirror images), 148 people for the test
the head has 2.6 million numbers, the frozen backbone 22 million
   step   0: 3 % of the points are right
   step  10: 5 % of the points are right
   step  30: 16 % of the points are right
   step  60: 38 % of the points are right
   step 100: 59 % of the points are right
   step 200: 70 % of the points are right
   step 300: 74 % of the points are right
   step 400: 76 % of the points are right
   step 500: 78 % of the points are right
   step 600: 78 % of the points are right
ViTPose on the same people: 96 % of the points are right
```

### `body3d.py`
```
dancer: 300 pictures, a person in 300 of them
   left upper arm  in the picture   3 to 139 pixels long, in 3D 14 to 27 centimetres
   right upper arm in the picture  24 to 118 pixels long, in 3D 16 to 30 centimetres
   left thigh      in the picture  52 to 148 pixels long, in 3D 34 to 43 centimetres
   right thigh     in the picture  83 to 156 pixels long, in 3D 25 to 37 centimetres
```

### `hands.py`
```
156 pictures, a hand in 156 of them
   second  0.0: 0 stretched: none
   second  0.4: 2 stretched: index finger, little finger
   second  0.5: 1 stretched: index finger
   second  1.5: 2 stretched: index finger, little finger
   second  1.6: 4 stretched: index finger, middle finger, ring finger, little finger
   second  1.7: 1 stretched: index finger
   second  1.8: 0 stretched: none
   second  2.9: 1 stretched: index finger
   second  3.0: 2 stretched: index finger, middle finger
   second  3.2: 0 stretched: none
   second  4.6: 3 stretched: middle finger, ring finger, little finger
   second  5.8: 2 stretched: ring finger, little finger
   second  5.9: 1 stretched: little finger
   second  7.2: 2 stretched: index finger, little finger
   second  8.1: 3 stretched: index finger, middle finger, little finger
   second  8.2: 2 stretched: index finger, little finger
   second  8.4: 1 stretched: little finger
   second  8.5: 0 stretched: none
   second  9.8: 1 stretched: index finger
   second  9.9: 2 stretched: index finger, middle finger
   second 10.0: 0 stretched: none
   second 11.0: 1 stretched: index finger
   second 11.4: 0 stretched: none
   second 11.6: 1 stretched: index finger
   second 12.1: 0 stretched: none
```

### `angles.py`
```
walking, left knee: between 126 and 180 degrees
walking, right knee: between 124 and 179 degrees
van: the back is up to 51 degrees away from upright; more than 45 degrees in 19 % of the time
dancer, 24 seconds, nobody falls: with only the first question, the rule shouts 2 times; with both questions, 0 times (his back is at most 37 degrees away from upright)
```

### `slowfast.py`
```
{'slow': '32.8 M numbers', 'fast': '0.5 M numbers', 'from fast to slow and head': '1.1 M numbers'}
   slow (80, 4, 56, 56)   fast (8, 32, 56, 56)
   slow (320, 4, 56, 56)   fast (32, 32, 56, 56)
   slow (640, 4, 28, 28)   fast (64, 32, 28, 28)
   slow (1280, 4, 14, 14)   fast (128, 32, 14, 14)
   slow (2048, 4, 7, 7)   fast (256, 32, 7, 7)
```

### `actions.py`
```
dancer
   SlowFast   tai chi 62 %, stretching leg 15 %, stretching arm 4 %
   Video Swin tai chi 51 %, lunge 35 %, stretching leg 4 %
two
   SlowFast   dancing ballet 39 %, doing aerobics 22 %, zumba 20 %
   Video Swin zumba 43 %, belly dancing 23 %, salsa dancing 12 %
four
   SlowFast   dancing macarena 30 %, salsa dancing 28 %, tap dancing 7 %
   Video Swin dancing macarena 85 %, salsa dancing 13 %, zumba 0 %
worker
   SlowFast   building cabinet 63 %, unloading truck 21 %, moving furniture 7 %
   Video Swin unboxing 48 %, moving furniture 34 %, building cabinet 7 %
van
   SlowFast   building cabinet 53 %, bookbinding 16 %, skateboarding 7 %
   Video Swin building cabinet 41 %, unboxing 38 %, unloading truck 3 %
wave
   SlowFast   stretching arm 51 %, sign language interpreting 22 %, presenting weather forecast 4 %
   Video Swin applying cream 40 %, sign language interpreting 35 %, fixing hair 7 %
gait
   SlowFast   lunge 10 %, swinging legs 7 %, dancing ballet 6 %
   Video Swin swinging legs 18 %, moving furniture 17 %, lunge 16 %
skate
   SlowFast   skateboarding 53 %, breakdancing 5 %, roller skating 3 %
   Video Swin skateboarding 54 %, parkour 11 %, breakdancing 5 %
street
   SlowFast   ski jumping 28 %, garbage collecting 26 %, cleaning gutters 20 %
   Video Swin driving car 83 %, pushing car 10 %, cleaning gutters 2 %
```

## Look twice
- A point is "right" in `heatmap_head.py` when it is closer than one tenth of the height of the person. This is a simple rule for our small test, and not the official COCO score.
- 600 people are very few. ViTPose has learned from many more photos of COCO, and its backbone has learned, too.
- The depth in `body3d.py` is a guess. The upper arm of the dancer should always have the same length, but it changes between 14 and 27 centimetres.
- The networks for actions know only 400 actions. "Walking" is not one of them, so for the man who walks, every answer is wrong, and the numbers are low.
- A high number can be wrong, too: our dancer is not doing tai chi.
- The rule for a fall is only an example. A real system needs many real tests, and it must never replace the help of a person.
- The film with the prosthetic leg is a film, and not a medical test. The angles are measured in a flat picture, so they are only right when the person walks across the picture.
- A stick figure has no face, but the way somebody walks can still show who it is. Ask the people first.

## Reading list
- Cao and others, OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields, IEEE TPAMI 2019, https://arxiv.org/abs/1812.08008
- Xu and others, ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation, NeurIPS 2022, https://arxiv.org/abs/2204.12484
- Sun and others, Deep High-Resolution Representation Learning for Human Pose Estimation (HRNet), CVPR 2019, https://arxiv.org/abs/1902.09212
- Jiang and others, RTMPose, 2023, https://arxiv.org/abs/2303.07399
- Martinez and others, A Simple yet Effective Baseline for 3D Human Pose Estimation, ICCV 2017, https://arxiv.org/abs/1705.03098
- Zhang and others, MediaPipe Hands, 2020, https://arxiv.org/abs/2006.10214
- Simonyan and Zisserman, Two-Stream Convolutional Networks for Action Recognition in Videos, NeurIPS 2014, https://arxiv.org/abs/1406.2199
- Carreira and Zisserman, Quo Vadis, Action Recognition? (I3D), CVPR 2017, https://arxiv.org/abs/1705.07750
- Feichtenhofer and others, SlowFast Networks for Video Recognition, ICCV 2019, https://arxiv.org/abs/1812.03982
- Bertasius and others, Is Space-Time Attention All You Need for Video Understanding? (TimeSformer), ICML 2021, https://arxiv.org/abs/2102.05095
- Tong and others, VideoMAE, NeurIPS 2022, https://arxiv.org/abs/2203.12602
- Zhang and others, ActionFormer, ECCV 2022, https://arxiv.org/abs/2202.07925
