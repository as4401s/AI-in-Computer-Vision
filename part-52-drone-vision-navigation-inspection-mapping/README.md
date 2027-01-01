# AI in Computer Vision 52: Drone vision: navigation, inspection, mapping

Code for the fifty-second video of the course. How does a drone fly safely, inspect a wind turbine or map a farm using its camera?

We fly through a hall without satellites, through a wood with one camera, and down to a landing pad. Then we look down: nine cars on a map of 60 million pixels, 77 photos that become one map, a field in a light that we can't see, and deer in a thermal picture.

## What the video covers
Cameras, gimbals and thermal sensors, visual-inertial odometry (camera and movement chip), how far a drone needs to stop, depth from one picture, event cameras, finding the landing pad, pixels on the ground, tiled inference (SAHI), boxes that turn (DOTA), tracking when the camera moves, photogrammetry and orthomosaics, NeRF and Gaussian splatting from the air, inspection of turbines, power lines and bridges, NDVI from a multispectral camera, finding animals with thermal pictures, battery and computer on board, remote ID, and the rules.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/tiles.py` | **Tiled inference:** a small network finds nine cars on a map of 8,832 x 6,780 pixels. |
| `code/ndvi.py` | **How green is this field?** From two raw pictures of a multispectral camera to the NDVI. |
| `code/vio.py` | Where am I, without satellites? A real flight with one camera and one movement chip (MSCKF). Needs only NumPy. |
| `code/fly_wood.py` | A simulated wood, one camera, a depth network, and a drone that flies to where it is free. |
| `code/landing_pad.py` | Finds the landing pad in 60 real pictures: the big square, or the small sign in the middle. |
| `code/find_deer.py` | Finds deer in 157 thermal pictures, and shows what a threshold does. |
| `code/track.py` | Who drives, and who waits, when the camera moves, too? |
| `code/height.py` | One small roof, five photos: at which height do they agree? |
| `code/make_map.py` | From a folder of drone photos to an orthomosaic and a height map. |
| `code/remote_id.py` | The number plate of a drone in 25 bytes. |
| `code/small_nets.py` | The two small networks. |
| `data/` | The map, two raw pictures of the field, the flight (movement chip and corners), test pictures and the trained networks. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python ndvi.py
python height.py
python track.py
python vio.py                       # about one minute
python remote_id.py

# the small networks
pip install torch
python tiles.py
python tiles.py whole
python landing_pad.py
python find_deer.py

# the wood: the depth network has 100 MB
pip install mujoco transformers
python fly_wood.py eyes 0-1
python fly_wood.py closed 0-20

# your own map: a folder of drone photos with satellite positions inside
pip install pycolmap
python make_map.py FOLDER_WITH_PHOTOS 0.5
```

## Expected output
Times and the last digits are different on every computer.

`python tiles.py`
```
the map: 8832 x 6780 pixels. The network: 797,317 numbers
63 tiles 9 cars
time: 2.6 seconds
```
`python tiles.py whole`: what happens when the whole map has to become small first?
```
the map: 8832 x 6780 pixels. The network: 797,317 numbers
the whole map, made small: a car has about 16 pixels left. 0 cars
```
`python ndvi.py`
```
shift between the two eyes: [-20.2  -4.9] pixels
ground 0.24
plants 0.87
```
`python vio.py`
```
the flight: 46.2 metres in 77.5 seconds
after 10 seconds: the chip alone is 0.2 metres off, chip and camera 0.8
after 20 seconds: the chip alone is 2.0 metres off, chip and camera 0.6
after 30 seconds: the chip alone is 7.9 metres off, chip and camera 0.5
after 77 seconds: the chip alone is 213.3 metres off, chip and camera 1.2
chip and camera, on average: 0.60 metres
```
`python landing_pad.py`
```
the square: found 44 of 50
the sign: found 29 of 30
one of both: 55 of 60 pictures
```
`python find_deer.py`
```
the network: 427,681 numbers. 157 pictures, 225 deer
threshold 0.5: 106 found, 5 mistakes
threshold 0.4: 190 found, 34 mistakes
threshold 0.3: 205 found, 155 mistakes
threshold 0.2: 211 found, 497 mistakes
```
`python track.py`
```
the simple tracker: 22 numbers for 12 cars
the drone's movement taken out: 14 numbers for 12 cars
  car  1: 31 km/h
  car  2: 33 km/h
  car  3: 33 km/h
  car  7: 32 km/h
  car  8: 30 km/h
  car  9: 32 km/h
  car 10: waits
  car 11: waits
  car 12: waits
  car 13: waits
```
`python height.py`
```
0 metres: they agree 0.27  ################
1 metres: they agree 0.42  #########################
2 metres: they agree 0.55  ################################
3 metres: they agree 0.62  #####################################
4 metres: they agree 0.41  ########################
best height: 2.8 metres
```
`python fly_wood.py eyes 0-20` ends with `with the depth network: 20 of 20`, and `python fly_wood.py closed 0-20` with `with closed eyes: 0 of 20`.

`python make_map.py` with the 77 photos of "Aukerman" and 0.5 metres:
```
the satellites are off by 1.13 metres on average
76 of 77 cameras, 29896 points
665 x 395 = 262,675 places, 54 heights
heights from 236.3 to 261.3 metres
```

## How the small networks learned
* **Cars** (`data/cars.pt`, about 800,000 numbers): five cars, cut out of photos of one park ("Brighton Beach"), painted in new colours and glued onto photos of two parks. So the computer knows exactly where every car is. The map in `data/` shows a third park that the network has never seen.
* **Landing pad** (`data/pad.pt`): the training pictures of the KIOS landing pad data set. The 60 test pictures were not used for training.
* **Deer** (`data/deer.pt`, about 430,000 numbers): 1,315 thermal pictures. The 157 test pictures come from the corrected split of the data set.

## Data, models and licences
| What | From | Licence |
|---|---|---|
| The map `data/map.jpg`, `data/five_photos/`, the crossing | "Aukerman", sample data of OpenDroneMap. We made the map from 77 photos | CC0 |
| `data/red.tif`, `data/near_infrared.tif` | "Bürgewald", sample data of OpenDroneMap, near Jülich, Germany | CC0 |
| Photos for the training of the car network | "Brighton Beach" and "Sheffield Park", sample data of OpenDroneMap (not in this folder) | BSD 2-Clause |
| The flight `data/flight.npz` | Edged-USLAM data set. We followed the corners and saved only their places | CC BY 4.0 |
| `data/landing/` | KIOS landing pad data set, made smaller by us | CC BY 4.0 |
| `data/deer/` | Thermal Drone Deer, flights of the BAMBI project | CC BY 4.0 |
| Depth Anything V2 Small | downloaded from Hugging Face | Apache 2.0 |
| OWLv2 (the big detector in the video) | downloaded from Hugging Face, not needed here | Apache 2.0 |

The code in this folder is free to use for learning.

## Papers
* Mourikis and Roumeliotis, A multi-state constraint Kalman filter for vision-aided inertial navigation, ICRA 2007
* Qin, Li and Shen, VINS-Mono, IEEE Transactions on Robotics 2018
* Falanga, Kleber and Scaramuzza, Dynamic obstacle avoidance for quadrotors with event cameras, Science Robotics 2020
* Akyon, Altinuc and Temizel, Slicing aided hyper inference and fine-tuning for small object detection (SAHI), ICIP 2022
* Xia and colleagues, DOTA: a large-scale dataset for object detection in aerial images, CVPR 2018
* Zhu and colleagues, Detection and tracking meet drones challenge (VisDrone), IEEE TPAMI 2021
* Yang and colleagues, Depth Anything V2, NeurIPS 2024
* Hirschmüller, Stereo processing by semiglobal matching and mutual information, IEEE TPAMI 2008
