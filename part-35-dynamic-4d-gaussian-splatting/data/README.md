# Data

`worked_examples.py` needs no data.

- `robot_chess.mp4`: download "A robot playing chess" by Pavel Danilyuk from Pexels, https://www.pexels.com/video/a-robot-playing-chess-8328103/ (Pexels License, free to use), and save it here. It is used by `one_film.py`.
- `robot_world/` is stored here: 18 short films of the same 40 moments, one per camera (`cam00.mp4` to `cam17.mp4`), and `cameras.json` with the places and directions of the cameras (see `load()` in `train_4d.py`). It is a small 3D world that we made for this video. The walking man is made from "Cesium Man" by Cesium (CC BY 4.0, changed: new clothes and colours). With your own cameras or your own 3D scene, save the films in the same way.
- Everything that the scripts make goes into `out/`.
