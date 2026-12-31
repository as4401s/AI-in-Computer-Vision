# AI in Computer Vision 43: Video Generation and Spatio-Temporal World Models: Cosmos and V-JEPA 2

Code for the forty-third video of the course. Can a model imagine what happens next in a video, and can a robot plan with that imagination?

We make a film small with a 3D causal VAE, count what attention over space and time costs, make films with AnimateDiff, hide a ball from V-JEPA 2, and train two small world models of our own. One moves a puck over a table, and one drives a car through a street.

## What the video covers
A film as a block of numbers, 3D filters, causal padding, the 3D causal VAE of Wan 2.1, spacetime tokens (tubelets), full and factorised attention (Wan 2.1, HunyuanVideo), time layers (AnimateDiff), what goes wrong in AI films, world models with actions, Cosmos from NVIDIA, why a simple network paints ghosts, latent prediction with V-JEPA 2 from Meta, collapse, planning with a picture of the goal, the cross-entropy method, zero-shot planning, mistakes that grow, and a car that sees a ball on the street.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand, with the latent prediction loss. Needs only NumPy. |
| `code/causal_padding.py` | A normal and a causal filter over time, and a test: does the past change when the future changes? |
| `code/tokens.py` | How many spacetime tokens has a film, and how much work are full and factorised attention? |
| `code/wan_vae.py` | A film becomes about 40 times smaller with the 3D causal VAE of Wan 2.1, and large again. |
| `code/generate_video.py` | Makes 16 pictures of a film out of noise, with the time layers or without them. |
| `code/two_futures.py` | A ball that falls left or right, and a network that paints two ghosts. |
| `code/fill_the_hole.py` | V-JEPA 2 says where the ball is, while nobody can see it. |
| `code/table_world.py`, `code/road_world.py` | Two tiny worlds that give pictures: a table with a puck, and a street with a ball. |
| `code/world_model.py` | **The world model:** encoder, predictor, and a painter that only we need. |
| `code/dream.py` | How many centimetres is the dream wrong after 1, 5, 10, 20 and 30 steps? |
| `code/plan.py` | **The planner:** 400 plans, the best 40, and again. 100 new tasks. |
| `code/drive.py` | The car imagines three futures: faster, same speed, brake. |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. The trained small networks are in `data/out`, so you can start at once.

```
pip install -r ../../requirements.txt
python worked_examples.py
python causal_padding.py
python tokens.py
python two_futures.py
python dream.py
python plan.py                  # about 10 minutes
python plan.py show 3           # one task as pictures
python drive.py
python drive.py show 260

python fill_the_hole.py         # loads V-JEPA 2 at the first start (1.3 GB)
python wan_vae.py my_film.mp4   # loads the VAE of Wan 2.1 at the first start (508 MB)
python generate_video.py "a hot air balloon floating over a green valley, morning light, photo, realistic" 1

# train the world models yourself, without a graphics card
python world_model.py table 6000     # about an hour
python world_model.py paint table
python world_model.py road 4000
python world_model.py paint road
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
1. causal padding (mean of three frames)
   normal filter, frame 4: 4. The last frame becomes 50: 19
   causal filter, frame 4: 3. The last frame becomes 50: 3
   causal filter, frame 2: (2 + 1 + 0) / 3 = 1
2. attention
   3 moments with 4 tiles: full 144   factorised 48 + 36 = 84   (1.7 times less)
   21 moments with 1560 tiles: full 1,073,217,600   factorised 51,105,600 + 687,960 = 51,793,560   (20.7 times less)
3. the ball goes left or right. One pixel on the left side: 1 with the ball, 0 without it
   the network says 1.0: mistakes 0.0 and 1.0, mean 0.5
   the network says 0.5: mistakes 0.25 and 0.25, mean 0.25
4. latent prediction
   0.2
   2
5. the cross-entropy method: the hand is at 2, the goal is at 7
   moves [-1  1  4  8]: the hand is at [ 1  3  6 10], distance [6 4 1 3]. The best two: [4 8], their mean 6.0
   moves [5 6 7 8]: the hand is at [ 7  8  9 10], distance [0 1 2 3]. The best two: [5 6], their mean 5.5
```

### `causal_padding.py`
```
the film                      1.00   2.00   3.00   4.00   5.00
normal padding  (1 and 1)     1.00   2.00   3.00   4.00   3.00
causal padding  (2 and 0)     0.33   1.00   2.00   3.00   4.00
the last frame is changed to 50:
normal padding  (1 and 1)     1.00   2.00   3.00  19.00  18.00   <- frame 4 has changed, too
causal padding  (2 and 0)     0.33   1.00   2.00   3.00  19.00   <- only frame 5 has changed
normal 3D filter: frames that have changed: [5, 6, 7, 8, 9]
causal 3D filter: frames that have changed: [6, 7, 8, 9]
a film of one frame works, too: (1, 8, 1, 32, 32)  so the same network can read a photo
```

### `tokens.py`
```
the film          81 frames x 480 x 832 x 3 colours = 97,044,480 numbers
the latent        21 x 60 x 104 x 16 channels = 2,096,640 numbers, 46 times fewer
the tokens        21 time steps x 1,560 tiles = 32,760 spacetime tokens
full attention    every token looks at every token: 32,760 x 32,760 = 1,073,217,600 looks
factorised        first inside of every time step:  21 x 1,560 x 1,560 = 51,105,600
                  then along the time:              1,560 x 21 x 21 = 687,960
                  together 51,793,560, 20.7 times less work
```

### `two_futures.py`
```
the network paints 0.0: the mean squared mistake is (1.00 + 0.00) / 2 = 0.500
the network paints 0.5: the mean squared mistake is (0.25 + 0.25) / 2 = 0.250
the network paints 1.0: the mean squared mistake is (0.00 + 1.00) / 2 = 0.500
the trained network: red in the middle of the left ball 0.52, of the right ball 0.54. A real ball has 0.98, and an empty place 0.08
```

### `fill_the_hole.py` (the last lines)
```
90 moments with the ball in the hole. The guess is wrong by 0.6 tubes sideways, and 0.6 up or down
distance from the real place: 0.90 tubes
real place and guessed place go together: correlation 0.94
```

### `wan_vae.py` with the highway film
```
the network: 127 million learned numbers
the film   (1, 3, 17, 256, 448) 5,849,088 numbers
the latent (1, 16, 5, 32, 56) 143,360 numbers, 41 times fewer
PSNR of the film that comes out again: 37.0 dB
the last four frames are black. The five parts of the latent change by [0.0, 0.0, 0.0, 0.0, 3.2869]
```

### `dream.py`
```
with open eyes: finger 1.7 cm, puck 1.3 cm
after  1 steps in the dream: finger  2.3 cm, puck  1.8 cm
after  5 steps in the dream: finger  4.0 cm, puck  3.6 cm
after 10 steps in the dream: finger  5.7 cm, puck  5.5 cm
after 20 steps in the dream: finger 10.0 cm, puck 11.5 cm
after 30 steps in the dream: finger 13.2 cm, puck 18.0 cm
```

### `plan.py`
```
the table is 100 cm wide. 100 new tasks:
at the start                 puck to goal:  27.7 cm    at the goal (less than 5 cm):   0 of 100
random moves                 puck to goal:  25.1 cm    at the goal (less than 5 cm):   0 of 100
with imagined futures        puck to goal:   5.6 cm    at the goal (less than 5 cm):  79 of 100
```

### `drive.py`
```
300 new streets. The dream says crash or no crash, and it is right in 870 of 900 futures (97 %)
keeps its speed          crashes: 136 of 300    way: 19.4 m
drives faster            crashes: 156 of 300    way: 33.4 m
always brakes            crashes:  22 of 300    way:  2.2 m
imagines three futures   crashes:  22 of 300    way: 18.4 m
```

## Good to know
- The table and the street are **simulations** that we wrote for this video. They are toys. A real robot and a real car need far larger models, and many more tests.
- Our small world models are trained from random play. They never see the task.
- At first, our street model **forgot the ball**: it predicted the car very well, but the place of the ball was not in its 128 numbers. So `world_model.py` also asks "is this a crash?" while it learns. If you take these lines out, you can see the red cloud from the video.
- The painter learns after the world model. It only shows us the latents, and nothing depends on it.
- The films from `generate_video.py` are made by an AI model. They show things that nobody has filmed.
- The numbers for the real robot in the video come from the paper about V-JEPA 2, table 3. We have not measured them.

## Models and licences
| Model | Licence |
|---|---|
| Our small world models and the network with two ghosts | our own work |
| VAE of Wan 2.1 (Alibaba) | Apache 2.0 |
| V-JEPA 2, ViT-L (Meta) | MIT |
| AnimateDiff-Lightning, 4 steps (ByteDance) | CreativeML OpenRAIL-M |
| Stable Diffusion 1.5 | CreativeML OpenRAIL-M |

## Read more
- Assran and others, [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985), 2025
- NVIDIA, [Cosmos World Foundation Model Platform for Physical AI](https://arxiv.org/abs/2501.03575), 2025
- Wan team, [Wan: Open and Advanced Large-Scale Video Generative Models](https://arxiv.org/abs/2503.20314), 2025
- Kong and others, [HunyuanVideo](https://arxiv.org/abs/2412.03603), 2024
- Guo and others, [AnimateDiff](https://arxiv.org/abs/2307.04725), 2023
- Ha and Schmidhuber, [World Models](https://arxiv.org/abs/1803.10122), 2018
