# AI in Computer Vision 51: How a robot finds and grabs things it has never seen

Code for the fifty-first video of the course. How does a robot find an object it has never seen, pick it up and put it where you asked?

We start with closed eyes, and then we solve one problem after the other: where the camera sits (hand-eye calibration), where the thing is (an open detector that understands words), where two fingers can hold it (grasp detection on a depth picture), what to do when somebody pushes it (visual servoing), how hard to press, how to find the way through an office, and why a network that only knows a clean simulation is in trouble in the real world.

## What the video covers
Eye in hand and eye to hand, hand-eye calibration with AX = XB, open-vocabulary detection, object pose, grasp detection from shape, friction, practice without a teacher, 6-DoF grasp detection with GraspNet and AnyGrasp, visual servoing, grip force and tactile skin, maps from one walk, semantic maps that understand words, ConceptFusion, the shortest way, mobile manipulation, sim-to-real with domain randomisation, vision-language-action models, and safety around people.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/word_to_grasp.py` | **From a word to a place for the fingers:** an open detector, a depth picture, and a grasp from above. Works without the robot. |
| `code/hand_eye.py` | Hand-eye calibration with 12 pictures of a chessboard and OpenCV. How many looks do we need? |
| `code/get_things.py` | Downloads the robot arm and the 64 scanned things. Needed for everything below. |
| `code/robot_world.py` | The robot kitchen: an arm with 7 joints, a hand, a camera in the hand, things on a table (MuJoCo). |
| `code/grasp.py` | Where can two fingers hold this thing? A height map, 18 directions, 5 openings. |
| `code/grasp_test.py` | 64 things, 320 tries: eyes closed, the middle, our rule, and up to five tries. |
| `code/practise.py` | The robot practises alone, and a small network learns from 8,448 tries. |
| `code/servo.py` | Look once, or look all the time? Somebody pushes the thing, or the camera sits wrong. |
| `code/hold.py` | A glass that gets heavier, and fingers that can feel. |
| `code/map_words.py` | A map of a real office that understands words. |
| `code/way.py` | From the map to a way for the robot (A*). |
| `code/wish.py` | You say what you want, and the robot puts it into the green box. |
| `code/sim_to_real.py` | Finds the red mug in 150 real photos, after training with simulated pictures only. |
| `data/` | The chessboard pictures, one table picture with depth, the robot's tries, the office map, the networks, the real photos. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python hand_eye.py
python hand_eye.py looks

# words: 0.6 GB for the detector OWLv2
pip install torch transformers
python word_to_grasp.py
python word_to_grasp.py "a yellow school bus"
python map_words.py "scissors"
python way.py

# the robot: about 250 MB for the arm and the things
pip install mujoco scipy
python get_things.py
python grasp.py
python servo.py
python hold.py
python wish.py 7
python grasp_test.py shape 1          # a few minutes
python practise.py test 1
python sim_to_real.py
```

## Expected output
Times and the last digits are different on every computer.

`python worked_examples.py`: every number that the video calculates by hand.
```
One degree: how far is the hand off?
------------------------------------
the camera is turned by 1 degrees, the thing is 60 cm away: 1.0 cm
the camera is turned by 2 degrees, the thing is 90 cm away: 3.1 cm

Hand-eye calibration: A X = X B, with simple numbers
----------------------------------------------------
first A, then X: [0.156 0.032 0.085]
first X, then B: [0.156 0.032 0.085]  the same place

GraspNet: one layer, and how many grasps?
-----------------------------------------
from 256 numbers to 302: 256 x 302 + 302 = 77,614 weights
12 turns x 4 depths for 1,024 points: 49,152 grasps, and every one gets a score

How hard do I have to hold? force = weight / (2 x friction)
-----------------------------------------------------------
our cup, 200 grams: 2 / (2 x 0.5) = 2 newtons for each finger
think for yourself, 400 grams: 4 / (2 x 0.5) = 4 newtons for each finger

Visual servoing: speed = number x error x distance / focal length
-----------------------------------------------------------------
60 pixels x 30 cm / 600 = 3 cm. With a two in front: 6 cm per second
an error of 54 mm, and 40 % less with every look: [54, 32, 19, 12, 7, 4]

How close may a human come? (speed and separation, ISO 10218-2:2025)
--------------------------------------------------------------------
the human walks                     64 cm
the arm goes on until it notices    10 cm
the arm brakes                      15 cm
the camera could be wrong           10 cm
together                            99 cm

Question 2: the right thing, and a good grasp
---------------------------------------------
0.9 x 0.8 = 0.72
```

`python hand_eye.py`, and with `looks`: the error gets smaller with every picture (the middle of 8 robots with 40 draws each).
```
[[65. ]
 [-0.1]
 [35. ]]
we have put it at [65  0 35] mm. Wrong by 0.09 mm

3 looks: wrong by 2.10 mm
 4 looks: wrong by 1.33 mm
 5 looks: wrong by 1.11 mm
 7 looks: wrong by 0.81 mm
10 looks: wrong by 0.64 mm
15 looks: wrong by 0.51 mm
20 looks: wrong by 0.45 mm
25 looks: wrong by 0.41 mm
```

`python word_to_grasp.py`: from the words "a green mug" to a place for the hand.
```
place [ 0.61 -0.11  0.05] 
angle 90 
open  30

(metres, degrees, millimetres)
'a green mug': score 0.27, box [285, 392, 439, 563]. The picture: word_to_grasp.png
```

`python map_words.py`: 30 questions to the map of an office.
```
right a globe                                  at [0.19 0.46 1.34]
right a yellow dice                            at [-0.07  0.83  0.83]
right a teddy bear                             at [-1.5  -1.13  0.8 ]
right a rubber duck                            at [-0.41 -0.77  0.73]
right a power drill                            at [-1.92 -0.19  0.83]
right scissors                                 at [-0.85  0.53  0.71]
right a computer mouse                         at [ 0.11 -0.65  0.71]
right a stapler                                at [-0.88 -0.54  0.74]
right a blue cup                               at [-1.72  0.62  0.78]
right a white cup                              at [-1.49  0.52  0.75]
right a plastic bag                            at [-1.65  0.23  0.95]
right an orange bucket                         at [0.61 0.23 0.19]
right a black bucket                           at [-2.12 -0.19  0.2 ]
right a keyboard                               at [-1.34 -0.45  0.72]
WRONG a plate                                  at [-1.09  0.63  0.77]
right a robot arm                              at [ 0.31 -0.13  1.13]
right a computer screen                        at [-1.42 -0.27  0.95]
right a red and white pole                     at [0.44 0.14 0.76]
right books                                    at [-0.66 -0.63  0.75]
right an office chair                          at [0.11 1.08 0.48]
--- with the name: 19 of 20

right something to drink from                  at [-1.45  0.17  0.78]
WRONG something to cut paper                   at [-0.2   0.49  0.87]
WRONG something to make a hole in the wall     at [-0.7   0.31  0.96]
WRONG something to sit on                      at [-1.53 -1.25  0.77]
WRONG a toy for the bathtub                    at [-1.53 -1.25  0.77]
right something to hug                         at [-1.5  -1.13  0.8 ]
right a map of the world                       at [0.19 0.46 1.34]
right something to roll in a board game        at [-0.07  0.83  0.83]
WRONG something to put rubbish in              at [ 0.55 -0.6   0.24]
right something to type with                   at [-0.26 -0.59  0.71]
--- without the name: 5 of 10
```

`python way.py`
```
4616 free fields. The robot can stand at 123 places near the thing.
It goes to [-1.43  1.32], and the way is 5.7 metres long.
the picture: way.png
```

`python grasp.py`
```
place  [ 0.526 -0.093  0.049] m
angle  120 degrees
width  6 mm, score 0.85
in the hand: yes  (the picture: grasp.png)
```

`python servo.py`
```
pushed 5 cm, look once: lost
look  1: the error is  53.6 mm,   0 degrees
look  2: the error is  32.5 mm,   0 degrees
look  3: the error is  16.3 mm,   0 degrees
look  4: the error is   9.0 mm,   0 degrees
look  5: the error is   5.6 mm,   0 degrees
look  6: the error is   4.0 mm,   0 degrees
look  7: the error is   1.8 mm,   0 degrees
look  8: the error is   1.0 mm,   0 degrees
look  9: the error is   0.3 mm,   0 degrees
look 10: the error is   0.6 mm,   0 degrees
look 11: the error is   1.3 mm,   0 degrees
look 12: the error is   1.2 mm,   0 degrees
pushed 5 cm, look all the time: in the hand
```

`python hold.py`
```
The rule: 0.2 kg x 9.81 / 2 fingers / friction 0.5 = 2.0 newtons for each finger

0.2 kg, 1.5 newtons: it slips
0.2 kg, 2.0 newtons: it slips
0.2 kg, 2.3 newtons: it stays
0.2 kg, 3.0 newtons: it stays

Now we pour water into it, from 0.2 to 0.6 kg.
always 3 newtons:     it slips at 0.33 kg
fingers that can feel: it stays with 7.6 newtons
```

### The long tests (each needs minutes or hours)
| Command | What it does | Our result |
|---|---|---|
| `python grasp_test.py dark` | close the hand somewhere on the thing, 64 things, 5 times each | 61 of 320 (19 %) |
| `python grasp_test.py middle` | the middle of the thing, across its short side | 182 of 320 (57 %) |
| `python grasp_test.py shape` | our rules for two good sides | 298 of 320 (93 %) |
| `python practise.py test` | 100 tries with 20 things that the network has never seen | somewhere: 43 %, our rules: 94 %, the network that practised: 91 % |
| `python servo.py test nothing` | nobody pushes: look once / look all the time | 91 % / 89 % |
| `python servo.py test push` | somebody pushes the cup 5 cm | 15 % / 84 % |
| `python servo.py test camera` | the camera is mounted a bit wrong | 59 % / 84 % |
| `python servo.py degrees` | the camera is turned by 0, 1 and 2 degrees, look all the time | 92 %, 89 %, 84 % |
| `python wish.py all` | 100 wishes in words, from the words to the thing in the hand | 80 the right thing, 11 the wrong thing, 9 lost |
| `python sim_to_real.py` | find the mug in 150 real photos | trained with clean pictures: 45, 25 and 42 %, trained with crazy pictures: 91, 98 and 100 % |

## Data and licences
| What | From | Licence |
|---|---|---|
| The 64 things (downloaded by `get_things.py`) | Google Scanned Objects, prepared for MuJoCo by Kevin Zakka | CC BY 4.0 |
| The robot arm (downloaded by `get_things.py`) | MuJoCo Menagerie, Franka Emika Panda | Apache 2.0 |
| The office: map, things and their 512 numbers (`data/office`) | TUM RGB-D data set, freiburg3_long_office_household, our own calculation | CC BY 4.0 |
| The red mug and its 150 photos (`data/mug`) | YCB-Video, BOP version, made smaller | MIT |
| The detector OWLv2 (downloaded) | google/owlv2-base-patch16-ensemble | Apache 2.0 |
| Chessboard, table, tries, networks | our own simulation and training | as this repository |

## Papers
- Fang and others, GraspNet-1Billion, CVPR 2020
- Fang and others, AnyGrasp, IEEE T-RO 2023, arXiv 2212.08333
- Jatavallabhula and others, ConceptFusion, RSS 2023, arXiv 2302.07241
- Liu and others, OK-Robot, 2024, arXiv 2401.12202
- Tobin and others, Domain randomization for transferring deep neural networks from simulation to the real world, IROS 2017, arXiv 1703.06907
