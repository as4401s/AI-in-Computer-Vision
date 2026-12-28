# AI in Computer Vision 27: Native 3D Point Tracking and Scene Flow: SpatialTrackerV2 and TAPIP3D

Code for the twenty-seventh video of the course. We follow points not only in the picture, but in the real room, in metres, while the camera and the objects both move.

## What the video covers
From a pixel and a depth to a place in the room, scene flow, why points jump when a network guesses the depth of every picture alone (jitter), a scale and a shift for every picture, ego-motion and the motion of the thing, one common world for all pictures (TAPIP3D), the rule "as rigid as possible" with a weight for every pair of points, and the pipeline of SpatialTrackerV2.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/rigidity.py` | The as-rigid-as-possible penalty in two lines, the weights, and a function that moves noisy points until they are rigid. |
| `code/small_world.py` | A small world where the truth is known: a box drives, a camera walks. What do the two tricks bring? |
| `code/real_desk.py` | A real desk that stands still, and a camera that walks around it. Do our 3D points stand still, too? |
| `code/robot_blocks.py` | A block in the hand of a robot. Does it keep its shape in 3D? |
| `code/drone_map.py` | A drone film without the ego-motion: all pictures on one map, and the way of a car. |
| `code/tapip3d_tool.py` | Prepares the desk film for TAPIP3D. The tracker itself is shown, **not run** by us, because it needs a graphics card. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python rigidity.py
python small_world.py
python real_desk.py
python robot_blocks.py
python drone_map.py
```

- `worked_examples.py`, `rigidity.py` and `small_world.py` need no network and no film.
- `real_desk.py` needs a film from the TUM RGB-D dataset, see `data/README.md`. It fetches Depth Anything V2 (small, about 100 MB), and BootsTAPIR with the code of part 26.
- `robot_blocks.py` uses the robot films of part 26, and `drone_map.py` uses the film and the tracks of part 25.

## Licences of the networks (December 2026)
| Network | Licence | Here |
|---|---|---|
| Depth Anything V2 Metric Indoor, small | Apache 2.0 | run |
| BootsTAPIR | Apache 2.0 | run |
| TAPIP3D | Apache 2.0, but it needs a graphics card | input prepared, not run |
| SpatialTrackerV2 | CC BY-NC 4.0: no commercial use | explained, not run |

The weights are not stored in this repository.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
1. From the picture into the room: a pixel, a depth, and the focal length f = 500
   100 pixels right of the middle, 2.0 m away: 100 * 2.0 / 500 = 0.40 m to the right
   100 pixels right of the middle, 1.8 m away: 100 * 1.8 / 500 = 0.36 m to the right
   100 pixels right of the middle, 2.2 m away: 100 * 2.2 / 500 = 0.44 m to the right

2. The depth jumps, so the point jumps
   the point stands still at 2 m, but the network says 1.8 and 2.2: the point jumps 0.4 m back and forth

3. Scene flow: an arrow in 3D, with a length in metres
   from [1. 0. 5.] to [1.3 0.  4.6]: 0.3 m to the right, 0.4 m nearer   length 0.5 m

4. The camera moves, and the object moves too
   the camera steps 0.5 m to the right, so everything that stands still moves -0.5 m
   our point moves -0.2 m: its own movement is -0.2 - (-0.5) = 0.3 m to the right

5. Repair a depth with a scale and a shift: true = a * network + b
   the network says [0.25 0.75], the truth is [2. 4.]: a = 4, b = 1
   now a third point: the network says 0.50, so it is 3 m away

6. As rigid as possible: do two points keep their distance?
   at the start: A [0. 0.], B [3. 4.]   distance 5
   track 1: A [1. 0.], B [4. 4.]   distance 5   penalty |5 - 5| = 0
   track 2: A [1. 0.], B [7. 8.]   distance 10   penalty |10 - 5| = 5

7. The penalty counts only for points that belong together (weight s)
   two points on the same box: s = 1, so 1 * 5 = 5
   a point on the box, a point on the floor: s = 0, so 0 * 5 = 0

8. Pause and try: 50 pixels right of the middle, 4 m away, f = 500
   50 * 4 / 500 = 0.4 m to the right

9. Pause and try: the distance was 10 centimetres, now it is 13. The points belong together
   1 * |13 - 10| = 3

10. Question two: scale 2, shift 1, and the network says 1.5
   2 * 1.5 + 1 = 4 metres
```

### `rigidity.py`
```
the distance of the two points in three pictures: [5.0, 5.0, 10.0]
   picture 2: penalty |5 - 5| = 0
   picture 3: penalty |10 - 5| = 5
```

### `small_world.py`
```
the points on the box                 wrong by      jump from picture to picture
   every picture alone          39.2 cm         56.5 cm
   + a scale and a shift         5.3 cm          7.5 cm
   + as rigid as possible        2.4 cm          0.4 cm
do they belong together? box and box 0.72, floor and floor 0.86, box and floor 0.00

from picture 20 to 25, an arrow in 3D is so long:
   as the camera sees it:      floor  23.9 cm   box  23.9 cm
   without the camera motion:  floor   1.7 cm   box  20.2 cm   (truth: 0.0 and 20.3)
```

### `real_desk.py`
```
52 of 64 points, 65 pictures, the camera walks 3.2 m
   depth sensor             away from its usual place   3.6 cm, jump from picture to picture   2.1 cm
   network, picture alone   away from its usual place  10.4 cm, jump from picture to picture   6.3 cm
   + scale and shift        away from its usual place   6.0 cm, jump from picture to picture   3.6 cm
```

### `robot_blocks.py`
```
red: 5 points, 9 pictures; a distance is usually 2.0 cm away from its middle, then 0.1 cm
green: 6 points, 187 pictures; a distance is usually 2.9 cm away from its middle, then 0.2 cm
```

### `drone_map.py`
```
180 pictures, the white car is found in 160 of them (in the others, a tree hides it)
in the picture, the car is never more than 65 pixels away from its first place
on the map, it drives 1288 pixels: about 63 metres in 18 seconds, or 13 kilometres per hour
```

## Look twice
- In `small_world.py` the truth is known, because we have built the world. In a real film nobody gives us the truth.
- On the desk, "its usual place" is the middle of all places of one point. So we measure how quiet a point is, and not if it is at the right place.
- The scale and the shift on the desk use one more fact: that everything stands still. SpatialTrackerV2 finds them without this help.
- 12 of the 64 points on the desk are left out, because they are hidden too often, or because they have too few depths from the sensor.
- In the robot film, nobody knows the lens and the true metres. So we only look at how much the distances jump.
- `drone_map.py` works because the ground is nearly flat. With hills or high houses, one map is not enough. The metres come from the length of the car (about 4.5 metres), so they are only a rough number.
- A few pairs in the small world get a wrong weight, by chance: a point on the floor that stays at the same distance from the box for the whole film.
- A point on an edge is hard: its depth belongs once to the front, and once to the back. The two tricks do not repair this.

## Reading list
- Xiao and others, SpatialTracker: Tracking Any 2D Pixels in 3D Space, CVPR 2024, https://arxiv.org/abs/2404.04319 (the as-rigid-as-possible rule is equation 4)
- Xiao and others, SpatialTrackerV2: 3D Point Tracking Made Easy, ICCV 2025, https://arxiv.org/abs/2507.12462
- Zhang, Ke, Harley and Fragkiadaki, TAPIP3D: Tracking Any Point in Persistent 3D Geometry, NeurIPS 2025, https://arxiv.org/abs/2504.14717
- Sorkine and Alexa, As-Rigid-As-Possible Surface Modeling, Symposium on Geometry Processing 2007
- Vedula and others, Three-Dimensional Scene Flow, ICCV 1999
- Yang and others, Depth Anything V2, NeurIPS 2024, https://arxiv.org/abs/2406.09414
- Sturm and others, A Benchmark for the Evaluation of RGB-D SLAM Systems, IROS 2012 (the desk film)
