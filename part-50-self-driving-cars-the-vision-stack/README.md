# AI in Computer Vision 50: How a self-driving car sees the road

Code for the fiftieth video of the course. How does a car turn cameras, a laser and radar into a decision to brake or steer?

We build a very good co-driver: he looks with many eyes, puts everything onto one map, guesses what the others could do next, compares 36 ways, and takes the cheapest.

## What the video covers
SAE levels 0 to 5, the operational design domain, cameras, LiDAR, radar, ultrasound, GNSS and IMU, what fog does to a camera and to a laser, sensor fusion, object detection, the long lens, from pixels to metres, lanes and traffic lights, tracking, BEVFormer and the bird's-eye view, occupancy networks, prediction with one and with six futures, a planner with a cost for every way, PilotNet and end-to-end driving, open loop and closed loop, UniAD, the rule of three and the RAND study, simulation and CARLA, edge cases, ISO 26262 and SOTIF, the rules of the United Nations, and the licences of driving datasets.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/detect.py` | Finds the cars in a picture of a real street and says how many metres away they are, as shown in the video. |
| `code/birds_eye.py` | The same picture as a small map, seen from above. |
| `code/predict.py` | Straight on, one guess, or six possible futures: trained on real movements from 103 streets. |
| `code/planner.py` | **The planner.** 36 ways, one cost for each of them, and 1,000 simulated streets. |
| `code/end_to_end.py` | Pictures in, the way out: a network in the style of PilotNet, tested on a real highway. |
| `code/drift.py` | **The best student.** Why a network that is perfect in the exam can still leave the road. |
| `data/` | One street, real movements, small highway pictures, and our trained networks. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python detect.py
python birds_eye.py
python predict.py
python planner.py
python planner.py 1000
python end_to_end.py
python drift.py
```

## Expected output

`worked_examples.py`
```
1. How far away is this car? One camera, one known height
---------------------------------------------------------
50 pixels high: 1.5 * 1000 / 50 = 30 m
25 pixels high: 1.5 * 1000 / 25 = 60 m
15 pixels high: 1.5 * 1000 / 15 = 100 m
14 pixels high: 1.5 * 1000 / 14 = 107 m
one pixel too few, and we are wrong by 7 m
  at 10 m, one pixel means about 0.1 m
  at 30 m, one pixel means about 0.6 m
  at 60 m, one pixel means about 2.4 m
  at 100 m, one pixel means about 6.7 m

2. How far away is this car? One flash of laser light
-----------------------------------------------------
200 ns * 0.3 m = 60 m there and back, so the car is 30 m away

3. The parking sensor: sound is slow
------------------------------------
1 m and back: 2 m / 343 m per second = 5.8 milliseconds

4. Three eyes that fail for different reasons
---------------------------------------------
0.1 * 0.1 * 0.1 = 0.001, one in 1000
this is only true if they fail independently. Three cameras in the same fog are blind together

5. From the picture to the road: where do the tyres touch the ground?
---------------------------------------------------------------------
2000 * 2 / 200 = 20 m

6. How fast is car number seven?
--------------------------------
1 m in 0.1 s = 10 m/s = 36 km/h

7. How many fields and cubes?
-----------------------------
the map from above:  200 * 200 = 40,000 fields of half a metre
the cubes:      200 * 200 * 16 = 640,000 cubes of 40 centimetres

8. Six places on the road, six ways to use the pedals
-----------------------------------------------------
6 * 6 = 36 ways

9. A child runs towards our lane. Can we drive on?
--------------------------------------------------
the child enters our lane after 2.0 s and leaves it after 3.2 s
we arrive after 2.5 s: brake!

10. How many miles without an accident prove that a car is safe?
----------------------------------------------------------------
3.00 / 1.09e-08 = 275 million miles without a single death
100 cars, day and night, at 25 miles per hour: 12.5 years
after 100 million miles without a death, the truth could still be 1 in 33 million miles

11. The two ways in question 3
------------------------------
it brakes: 5 + 2 = 7
it goes around: 15 + 1 = 16
the cheapest way wins: brake
```

`detect.py` (the first five things of each list)
```
car 0.94 {'xmin': 1532, 'ymin': 548, 'xmax': 1797, 'ymax': 712}
car 0.92 {'xmin': 1401, 'ymin': 533, 'xmax': 1576, 'ymax': 644}
car 0.88 {'xmin': 334, 'ymin': 494, 'xmax': 533, 'ymax': 619}
car 0.87 {'xmin': 1285, 'ymin': 506, 'xmax': 1435, 'ymax': 607}
car 0.87 {'xmin': 1103, 'ymin': 495, 'xmax': 1230, 'ymax': 601}
car 18.2 m ahead, 6.4 m to the right
car 25.9 m ahead, 6.8 m to the right
car 30.7 m ahead, -8.4 m to the right
car 33.7 m ahead, 6.7 m to the right
car 35.4 m ahead, 3.5 m to the right
```

`planner.py` (the street from the video; the car makes five plans in every second, and here you see every second one)
```
0.2 s   50 km/h   drive on    0   brake softly    8   go around   21   firm brake  19   full stop  69   -> the cheapest: 0
0.6 s   50 km/h   drive on    0   brake softly    8   go around   21   firm brake  19   full stop  69   -> the cheapest: 0
1.0 s   50 km/h   drive on  269   brake softly    8   go around   21   firm brake  19   full stop  69   -> the cheapest: 7
1.4 s   50 km/h   drive on  407   brake softly    8   go around  294   firm brake  19   full stop  69   -> the cheapest: 8
1.8 s   47 km/h   drive on  476   brake softly  318   go around  397   firm brake  22   full stop  70   -> the cheapest: 22
2.2 s   42 km/h   drive on  546   brake softly  388   go around  467   firm brake  26   full stop  72   -> the cheapest: 26
2.6 s   38 km/h   drive on  617   brake softly  458   go around  571   firm brake  29   full stop  74   -> the cheapest: 29
3.0 s   34 km/h   drive on  654   brake softly  528   go around  674   firm brake  33   full stop  75   -> the cheapest: 33
3.4 s   30 km/h   drive on  724   brake softly  565   go around  778   firm brake  36   full stop  76   -> the cheapest: 36
3.8 s   25 km/h   drive on  761   brake softly  634   go around  882   firm brake  39   full stop  77   -> the cheapest: 39
4.2 s   21 km/h   drive on  798   brake softly   56   go around  952   firm brake  42   full stop  78   -> the cheapest: 42
4.6 s   18 km/h   drive on  864   brake softly   49   go around  888   firm brake  43   full stop  79   -> the cheapest: 38
5.0 s   15 km/h   drive on   55   brake softly   49   go around  956   firm brake  44   full stop  79   -> the cheapest: 42
5.4 s   13 km/h   drive on   46   brake softly   47   go around 1058   firm brake  45   full stop  79   -> the cheapest: 44
5.8 s   15 km/h   drive on   46   brake softly   54   go around 1023   firm brake  60   full stop  89   -> the cheapest: 40
result: ok
```

`planner.py 1000`
```
everybody stands still: 396 crashes in 1000 streets
with prediction: 118 crashes in 1000 streets
with prediction, and slower next to vans: 20 crashes in 1000 streets
```

`predict.py`
```
round 1, 1945 pieces of cars
  straight on, after 1 second:    0.54 m
  straight on, after 3 seconds:   3.1 m
  one guess, after 3 seconds:     2.4 m
  the best of six futures:        1.0 m
round 2, 1931 pieces of cars
  straight on, after 1 second:    0.54 m
  straight on, after 3 seconds:   3.0 m
  one guess, after 3 seconds:     2.3 m
  the best of six futures:        0.9 m
```

`end_to_end.py`
```
252,746 numbers
188 pictures that the network has never seen
metres ahead:             10    20    30    40    50    60
our network is wrong by 0.09  0.16  0.24  0.37  0.55  0.78 m
always straight on:     0.24  0.51  0.80  1.11  1.45  1.83 m
```

`drift.py`
```
only perfect driving   mistake in the exam: 0.30 (1/km)   stays in the lane: 11 of 25 roads
also the way back      mistake in the exam: 0.40 (1/km)   stays in the lane: 25 of 25 roads
```
In the video, three pairs of networks drive on 25 roads each: the first kind stays in its lane on 35 of 75 roads, and the second kind on 75 of 75.

## Bigger data
The tests on all 103 streets of PandaSet and on 29 minutes of comma2k19 need the original data (many gigabytes). You can load both for free. Read the licence first: PandaSet is CC BY 4.0, comma2k19 is MIT. nuScenes and the Waymo Open Dataset are only for research, so they are not used here.

## Sources
- Hu and others, Planning-oriented Autonomous Driving (UniAD), CVPR 2023
- Li and others, BEVFormer, ECCV 2022
- Bojarski and others, End to End Learning for Self-Driving Cars (PilotNet), 2016
- SAE International, J3016, 2021
- Kalra and Paddock, Driving to Safety, RAND Corporation, 2016
