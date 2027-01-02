# The data of part 56

- `table1`: 48 photos (960 x 540) of our table, made by a small robot that drives around it. `000.seen.npz` and so on hold the outlines of the finder (made by `watch.py`), `cameras.npz` the exact cameras (`adjust.py`), `blobs.npz` the soft blobs (`splats.py`), `names.npz` their names (`semantic.py`), `things.json` and `map.npz` the finished map (`map3d.py` and `second_look.py`).
- `table2`, `table3`: the finished maps of two more tables, and one photo of each.
- `later.jpg`: the camera on the wall, after somebody has put a flashlight on the table.
- `hand.jpg`, `hand.json`: the photo of the camera in the hand, with the seven angles of the arm.
- `arm.npz`: points on the surface of the robot arm (Franka Emika Panda, MuJoCo Menagerie, Apache 2.0).
- `questions.json`, `answers_one_photo.json`, `answers_with_map.json`: the test of the video.
- `office`: which 48 pictures of the TUM RGB-D film "freiburg3_long_office_household" we use (`truth.json`), and our words for them. `get_office.py` takes the pictures out of the film.

The things on the tables are scanned objects from Google Scanned Objects (Google Research, CC BY 4.0). Everything else in the pictures is our own 3D scene.

## Depth Anything 3
`map3d.py` needs the program and the numbers of Depth Anything 3 Base (Apache 2.0). Put them here:

```
git clone --depth 1 https://github.com/ByteDance-Seed/depth-anything-3
huggingface-cli download depth-anything/DA3-BASE --local-dir da3-base
```

If they are somewhere else, tell the program with `DA3_CODE` and `DA3_NUMBERS`.
