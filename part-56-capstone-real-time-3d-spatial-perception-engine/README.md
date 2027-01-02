# AI in Computer Vision 56: The capstone: watch, map and answer

Code for the fifty-sixth and last video of the course. Can we put the whole course together into one system that watches, maps and answers questions about a scene?

A control room has many screens, and every screen shows a different view of the same building. But nobody in the room knows the whole building. So we build a system with three floors. Floor one watches the photos, floor two turns them into one map in 3D, and floor three answers questions. At the end, a robot arm asks: is the way free?

## What the video covers
Open-vocabulary detection and outlines, the choice between fast and flexible detectors, one pass from many photos to cameras and depth, bundle adjustment, the scale from printed markers, Gaussian splatting, semantic Gaussians, voting over many photos, DINOv3 features for every blob, free, full and never seen space, the scene graph, spatial queries, the way of a robot arm and its distance to everything, a language model with tools and a small critic, a test with 26 questions, a new thing on the table, a look behind a box, and a real office.

## The three floors
```
48 photos + 24 words
   |
   |  floor 1, watch:    watch.py          what is where in every photo? (OWLv2, SAM 2.1)
   v
   |  floor 2, the map:  map3d.py          one pass: cameras and depth (Depth Anything 3), then metres, votes, cubes
   |                     adjust.py         bundle adjustment: exact cameras
   |                     splats.py         soft blobs (Gaussian splatting), like in part 34
   |                     semantic.py       every blob gets a name
   |                     features.py       every blob gets a list of numbers (DINOv3)
   |                     second_look.py    unsure names: the language model looks again
   v
   |  floor 3, answer:   answer.py         scene graph, five tools, and a language model (Qwen3-VL-2B)
   |                     robot.py          the arm knows its own shape and its way
   v
"Yes. The closest thing is the big cardboard box, 6 cm away."
```

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/answer.py` | **The scene graph, the spatial queries and the agent.** Works at once, because the finished map of our table is in `data/table1`. |
| `code/view.py` | **A window in your browser** (viser): turn the map, find a thing, ask a question. |
| `code/live.py` | The camera on the wall sees something new. The map is repaired, and the same question gets a new answer. |
| `code/look_behind.py` | "I don't know" becomes "No", because the camera in the hand looks behind the box. |
| `code/test_questions.py` | The test: 26 questions about three tables, with one photo and with the map. |
| `code/watch.py`, `map3d.py`, `adjust.py`, `splats.py`, `semantic.py`, `features.py`, `second_look.py` | The steps from photos to a finished map. |
| `code/robot.py` | The shape of the arm, and which seven angles bring the hand to a place. |
| `code/get_office.py`, `real_room.py` | The same system in a real office (TUM RGB-D). |
| `code/small_raster.py`, `fast_raster.cpp` | The small renderer for blobs from part 34. |
| `data/table1` | 48 photos of our table, their outlines, and the finished map. |
| `data/table2`, `data/table3` | The finished maps of two more tables, and one photo of each. |
| `data/questions.json`, `data/answers_*.json` | The 26 questions with the true answers, and what our system said. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py

pip install numpy scipy
python answer.py ../data/table1 graph

# the language model: Qwen3-VL-2B, 4.3 GB, Apache 2.0, downloaded at the first start
pip install torch transformers pillow opencv-python
python answer.py ../data/table1 "How far is the mug from the alarm clock?"
python answer.py ../data/table1 "Can the arm carry the small box to the crate?"
python answer.py ../data/table1 "Is there room for the small box behind the big box?"
python live.py ../data/table1 ../data/later.jpg
python look_behind.py ../data/table1 ../data/hand.jpg
python test_questions.py map

pip install viser
g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC -o fast_raster.so fast_raster.cpp
python view.py ../data/table1
```

### Your own table
Print four markers (ArUco, 4 x 4, numbers 0 to 3), put them on the table, and measure the places of their corners. Write the places into `MARKERS` in `map3d.py`. Take about 48 photos around the table, and put them into a new folder, for example `data/mine`. Write your words into `data/mine/words.txt`, one word in every line. Then:

```
python watch.py ../data/mine                 # downloads OWLv2 and SAM 2.1
python map3d.py ../data/mine                 # needs Depth Anything 3, see data/README.md
python adjust.py ../data/mine
python splats.py ../data/mine 2400
python map3d.py ../data/mine                 # once more, with the exact cameras and the exact depth
python semantic.py ../data/mine
python second_look.py ../data/mine
python answer.py ../data/mine graph
```

## Expected output
`python answer.py ../data/table1 graph`
```
toy dinosaur         at x   87 cm, y    4 cm,  10 cm tall, seen in 46 photos
blue crate           at x   56 cm, y   46 cm,  17 cm tall, seen in 45 photos
big cardboard box    at x   26 cm, y  -43 cm,  30 cm tall, seen in 45 photos
green mug            at x   74 cm, y  -22 cm,  10 cm tall, seen in 45 photos
toy squirrel         at x   58 cm, y  -12 cm,  13 cm tall, seen in 44 photos
small cardboard box  at x   54 cm, y  -42 cm,  11 cm tall, seen in 40 photos
alarm clock          at x   66 cm, y   20 cm,  12 cm tall, seen in 40 photos
toy cactus           at x   30 cm, y   12 cm,  21 cm tall, seen in 39 photos
red flower pot       at x   78 cm, y  -52 cm,  12 cm tall, seen in 29 photos
toy fire truck       at x   84 cm, y   44 cm,  16 cm tall, seen in 20 photos
   blue crate  --next to, 1 cm--  alarm clock
   blue crate  --next to, 5 cm--  toy cactus
   blue crate  --next to, 5 cm--  toy fire truck
   big cardboard box  --next to, 12 cm--  small cardboard box
   green mug  --next to, 7 cm--  toy squirrel
```

`python live.py ../data/table1 ../data/later.jpg`
```
the camera is at [1.95 0.54 0.99], the markers fit to 0.6 pixels
new: flashlight at x 55 cm, y 7 cm, 6 cm wide and 24 cm tall
Can the arm carry the small box to the crate at a height of 25 cm?
before: Yes. At a height of 25 cm, the closest thing is the big cardboard box, 6 cm away. We want at least 5 cm.
now:    No. At a height of 25 cm, the closest thing is the flashlight, 0 cm away. We want at least 5 cm. But at a height of 30 cm, it works: there, the closest thing is the flashlight, 5 cm away.
```

`python look_behind.py ../data/table1 ../data/hand.jpg`
```
Is there room for the small box behind the big box?
before: I don't know. 85 percent of the place behind the big cardboard box was never seen by any camera. Somebody has to look first.
new: brass bell at x 5 cm, y -42 cm, 7 cm wide
now:    No. There is something behind the big cardboard box.
```

`python worked_examples.py`
```
How long is one? (the scale of the map)
  1.36 m / 0.65 = 2.1, so one unit of the network is 2.1 m long

All photos vote for a name (the sum of 'how sure' over all photos)
  the winner is: white mug. It's the wrong name, but on average the photos are only 0.16 sure
  the dinosaur: 0.63 sure, in 46 photos. So below 0.3, we ask the language model

One blob gets a name
  3 photos count, and 3 of them say: mug

What goes up the stairs?
  48 photos:        74.6 million numbers
  121,772 blobs:     1.7 million numbers, 14 for each blob
  the scene graph:  10 things with a name, a place and a size: 60 numbers

How far is it from the mug to the clock?
  9 x 9 = 81,  30 x 30 = 900,  together 981
  the root of 981 is 31 centimetres

How much room does the arm need?
  40 x 0.1 = 4 cm until it stops, plus 1 cm for the map: 5 cm
  the closest thing is 6.5 cm away: free

Three floors, and every floor is right 9 times out of 10
  0.9 x 0.9 x 0.9 = 0.73

Quiz 1: the corridor
  2 m / 0.5 = 4 m for one unit, and 1.5 x 4 = 6 m

Quiz 2: how much room does the robot need?
  50 x 0.2 + 2 = 12 cm
```

`python real_room.py ../data/office` (the last lines)
```
44 things, 903 distances: on average 4.8 cm wrong, half of them less than 4.1 cm
```

## Real numbers from the video
| What | Number |
|---|---|
| Finder and outlines (OWLv2 and SAM 2.1, 4 processor cores) | 5.5 seconds for one photo, 1,485 outlines in 48 photos |
| One pass of Depth Anything 3 Base (2 cores) | about 5 minutes for 48 photos, the cameras are 3.4 cm wrong on average |
| After bundle adjustment | 3,359 corners, 2.29 pixels wrong before and 0.24 after, 20 seconds, the cameras are 1.6 mm wrong |
| Blobs | 135,635 after 2,400 steps, PSNR 28.7 dB on hidden photos. For the pictures in the video, we clean up: almost invisible blobs, far ones, fog in free space and single specks of a wrong colour are left out. 121,772 stay |
| Distances between the things, compared with the truth | 1.15 cm wrong on average (table 1), 0.63 (table 2), 0.66 (table 3) |
| Names | 10 of 10 right after the second look |
| 26 questions | 5 right with one photo, 25 right with the map, with the same language model |
| The real office | 44 things, the distances are 4.8 cm wrong on average |

## Good to know
- We have built the three tables in the computer, so we know the truth about every thing. The arm isn't a real one, either.
- The map only knows what the cameras have seen. That's why `answer.py` has three answers: yes, no, and "I don't know".
- A language model must never be the emergency brake of a machine. That's the job of a simple, well-tested sensor.
- In the video, we also explain YOLO26, RF-DETR, SAM 3.1, SpatialTrackerV2, VGGT and a fine-tuned Qwen2.5-VL. The code here uses smaller or freer relatives.

## Models, data and licences
OWLv2, SAM 2.1, Depth Anything 3 Base and Qwen3-VL-2B: Apache 2.0. DINOv3 (only for `features.py`): DINOv3 License of Meta. The things on the tables: Google Scanned Objects, Google Research, CC BY 4.0. The robot arm: Franka Emika Panda from the MuJoCo Menagerie, Apache 2.0. The office: TUM RGB-D, Technical University of Munich, CC BY 4.0.

## Papers
- 3D Scene Graph: Armeni and others, ICCV 2019. Hydra: Hughes and others, RSS 2022. ConceptGraphs: Gu and others, 2023.
- LERF: Kerr and others, 2023. LangSplat: Qin and others, CVPR 2024. Semantic Gaussians: Guo and others, 2024. Feature 3DGS: Zhou and others, 2023.
- Depth Anything 3: Lin and others, 2025. VGGT: Wang and others, CVPR 2025. SpatialTrackerV2: Xiao and others, 2025. SAM 3: Carion and others, 2025.
- SpatialVLM: Chen and others, 2024. Qwen2.5-VL: Bai and others, 2025. Viser: Yi and others, 2025.
