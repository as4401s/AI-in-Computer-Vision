# Data

The films are not stored here. `code/clips.py` fetches them from Pexels (Pexels License: free to use).

| Name | What it shows | Page | Filmmaker |
|---|---|---|---|
| dancer | one dancer in a white room | https://www.pexels.com/video/video-of-a-man-dancing-7571381/ | Antoni Shkraba |
| two | two dancers | https://www.pexels.com/video/two-women-dancing-hip-hop-style-10264810/ | cottonbro studio |
| four | four friends on a roof | https://www.pexels.com/video/girl-friends-dancing-together-5935462/ | Kampus Production |
| worker | a man carries a box down the stairs | https://www.pexels.com/video/man-carrying-cardboard-box-5100042/ | Gustavo Fring |
| van | a man loads boxes into a van | https://www.pexels.com/video/two-men-loading-boxes-in-a-van-9507645/ | K2 Production |
| hand | a hand that makes signs | https://www.pexels.com/video/a-person-doing-hand-signs-9019617/ | Kevin Malik |
| wave | a woman waves and uses sign language | https://www.pexels.com/video/beautiful-woman-waving-and-doing-sign-language-10373845/ | RDNE Stock project |
| gait | a man walks with a prosthetic leg | https://www.pexels.com/video/a-man-with-prosthetic-leg-walking-4110675/ | ShotPot |
| skate | a skateboarder falls on a roof | https://www.pexels.com/video/person-falling-down-from-skateboard-2791953/ | cottonbro studio |

## Photos for `heatmap_head.py`
1. Download `val2017.zip` and `annotations_trainval2017.zip` from https://cocodataset.org/#download
2. Put the photos into `coco/val2017/`, and `person_keypoints_val2017.json` into `coco/`.

For the video, we took 345 photos with a CC BY licence. The licence of every photo is in the list `images` of the JSON file. The marked points are from COCO (CC BY 4.0). With all photos of val2017, you have more people, so your numbers will be better.

## Results
| File | What it is |
|---|---|
| `results/*.npz` (films) | the stick figures: number of the picture, box, and 17 times x, y and "how sure", made by `pose.py` |
| `results/dancer_3d.npz`, `results/hand.npz` | the points of MediaPipe, made by `body3d.py` and `hands.py` |
| `results/actions.json` | the best actions, for the whole film and for every window, made by `actions.py` |
