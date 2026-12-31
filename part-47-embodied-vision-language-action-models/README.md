# AI in Computer Vision 47: Robots that understand us: VLA models, ACT, OpenVLA and pi-zero

Code for the forty-seventh video of the course. How can a robot turn "put the red cup in the bin" and a camera view into smooth arm movements?

A robot has to say seven numbers, many times per second. We see why small mistakes grow, plan many steps at once (action chunks, ACT), turn movements into words (OpenVLA), draw smooth paths from noise (flow matching, pi-zero), and then we build our own small robot model that listens to a sentence.

## What the video covers
The loop of looking and moving, seven numbers for a hand, imitation learning, a learner driver and covariate shift, examples of the way back, a robot that waits for ever, action chunks, 0.99 to the power of 400, ACT with its encoder, decoder and style token, temporal ensembles, a real ACT model at work, vision-language-action models, 256 bins for a movement, Open X-Embodiment, left or right, flow matching for actions by hand, pi-zero with its action expert, our own small model with 5.2 million numbers, how it fails, and safety around a robot.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/learner_driver.py` | A small network learns to drive in a lane, once from perfect examples, and once with the way back. |
| `code/chunk_length.py`, `code/robot_world.py` | A small robot world with a hand and a cup. The same network plans 1, 5, 20, 50 or 100 steps at once. |
| `code/flow_paths.py` | Left or right around a box: a normal network against flow matching. |
| `code/act_policy.py`, `code/run_act.py` | **ACT** in plain PyTorch, with the trained weights from the LeRobot project, in the simulation with two arms. |
| `code/small_vla.py` | **Our own small robot model:** the frozen eye and words of SmolVLM-256M, and an action expert that learns with flow matching. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python learner_driver.py            # about 1 minute
python chunk_length.py              # about 1.5 minutes
python flow_paths.py                # about 10 seconds

# ACT: 0.2 GB for the model
pip install mujoco dm_control gym-aloha
python act_policy.py
python run_act.py
python run_act.py 100 20

# our own robot model: 0.5 GB for SmolVLM
python small_vla.py info
python small_vla.py ask ../data/robot/test_0003.jpg "Put the blue cup in the bin."
python small_vla.py ask ../data/robot/test_0003.jpg "The yellow one goes in the bin, please."
python small_vla.py test
python small_vla.py train 300
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
Why fewer decisions help: every decision is right 99 times out of 100
---------------------------------------------------------------------
400 decisions, all right: 0.99 ^ 400 = 0.018
  4 decisions, all right: 0.99 ^   4 = 0.961
pause and try, 300 steps in chunks of 50: 6 decisions
question 1, 200 steps in chunks of 40: 5 decisions

ACT: how many tokens?
---------------------
a picture of 480 x 640, and one token for every 32 x 32 pixels: 15 x 20 = 300
+ 1 token for the joints + 1 token for the style = 302

Overlapping plans: the average of three plans for the same moment
-----------------------------------------------------------------
(5.0 + 5.2 + 5.4) / 3 = 5.2 cm

OpenVLA: a movement becomes a token (256 pieces from -10 to +10 cm)
-------------------------------------------------------------------
one piece is 20 cm / 256 = 0.78 mm wide
3 cm: (3 + 10) / 20 = 0.65   x 256 = 166.4   token 166   and back: 3.01 cm
pause and try, no movement: token 128

pi-zero: flow matching for one number
-------------------------------------
the plan A = 6, the noise = -2, tau = 0.25:  0.25 x 6 + 0.75 x (-2) = 0.0
the right direction A - noise = 8.0   our network says 7, so the loss is 1.0
ten steps: [-2.0, -1.2, -0.4, 0.4, 1.2, 2.0, 2.8, 3.6, 4.4, 5.2, 6.0]
question 2, the plan 4 and the noise 1: direction 3
```

### `learner_driver.py`
```
the teacher only shows the middle    leaves the lane in 725 of 1000 drives   (for each of the ten drivers: [47, 54, 96, 22, 94, 100, 76, 47, 100, 89])
the teacher also shows the way back  leaves the lane in 0 of 1000 drives   (for each of the ten drivers: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
```

### `chunk_length.py`
```
50 examples, 18,130 pairs of what we see and what the person did next
plan   1 steps at once:  the cup is in the bin in   0%   it hits the cup in  13%   it waits for ever in  87%
plan   5 steps at once:  the cup is in the bin in   0%   it hits the cup in  15%   it waits for ever in  85%
plan  20 steps at once:  the cup is in the bin in  95%   it hits the cup in   2%   it waits for ever in   2%
plan  50 steps at once:  the cup is in the bin in  96%   it hits the cup in   3%   it waits for ever in   1%
plan 100 steps at once:  the cup is in the bin in  84%   it hits the cup in  15%   it waits for ever in   1%
```

### `flow_paths.py`
```
the normal network, in the middle of the way: 0.01 (0 = straight into the box)
flow matching, 200 paths: 50% on one side, 50% on the other side, 1% hit the box
```

### `act_policy.py` and `run_act.py`
```
the eye (ResNet-18)     11.2 million numbers
encoder, 4 layers       17.3 million numbers
decoder, 1 layer         5.4 million numbers
all together            34.2 million numbers
one picture + 14 angles -> (1, 100, 14) = 1 x 100 actions x 14 numbers

try 0: 4 of 4 points after 260 steps
1 of 1 tries work
```
In our test with 50 tries, the left hand got the cube 39 times. The people from LeRobot measured 83 % in 500 tries.

### `small_vla.py`
```
# python small_vla.py ask ../data/robot/test_0003.jpg "Put the blue cup in the bin."
step   right      up   front   fingers
   2    -1.1    -1.0     2.8   open
   4    -2.9    -2.7     7.2   open
   6    -4.7    -4.3    11.7   open
   8    -6.0    -5.5    14.9   open
  10    -6.1    -7.8    15.2   open
  12    -6.1   -12.2    15.1   open
  14    -6.1   -17.4    15.1   open
  16    -6.1   -22.2    15.1   open
where_it_looks.png shows where it points

# python small_vla.py test
60 plans on new tables
the pointing is 1.6 cm off (the middle one of all)
the grasp is    1.4 cm off, and 38 of 60 are exact enough
it goes to the wrong cup: 0 times
```
In the video, the model works in a loop: it looks, plans 16 movements, does 8 of them, and looks again. On 26 new tables with three sentences each, 62 of 78 cups landed in the bin, 16 cups fell over, and it never took the wrong cup. The 3D scene that draws the pictures is not in this folder, so here you test the plans one by one.

## What to remember
- Show a robot the way back, and not only the perfect way.
- Plan many steps at once, but not too many. Between two plans, the robot drives with closed eyes.
- If there are two good ways, don't take the average.
- Let the model point first. In our training, the plans were 8 cm off without pointing, and 3 cm with it, after about 600 steps.
- Check your examples. Ours said "go down" and "go up first" for almost the same place, and the robot did both, for ever.
- A real robot needs limits for speed and force, and a stop button. The model never has the last word.

## Models, data and licences
- ACT, trained by the LeRobot project (`lerobot/act_aloha_sim_transfer_cube_human`): Apache License 2.0. Downloaded at the first start
- gym-aloha: Apache License 2.0
- SmolVLM-256M-Instruct (Hugging Face): Apache License 2.0. Downloaded at the first start
- `data/`: our own pictures and our own trained expert, same licence as this repository

## Sources
- Zhao and others, Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ACT, ALOHA), RSS 2023: https://arxiv.org/abs/2304.13705
- Kim and others, OpenVLA, 2024: https://arxiv.org/abs/2406.09246
- Open X-Embodiment, 2023: https://arxiv.org/abs/2310.08864
- Black and others, pi-zero, 2024: https://arxiv.org/abs/2410.24164
- Shukor and others, SmolVLA, 2025: https://arxiv.org/abs/2506.01844
- NVIDIA, GR00T N1, 2025: https://arxiv.org/abs/2503.14734
- Ross and others, DAgger, 2011: https://arxiv.org/abs/1011.0686
