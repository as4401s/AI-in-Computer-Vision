# Data

Everything here comes from the **YCB-Video** data set in the form of the BOP benchmark, https://huggingface.co/datasets/bop-benchmark/ycbv , **MIT License** (as stated by the BOP benchmark), by Xiang, Schmidt, Narayanan and Fox.

- `objects/01.npz` to `21.npz`: the 21 scanned things, each one with 30,000 coloured points (made by `prepare_objects.py`). Number 14 is the mug. It is not in the training.
- `mug/`: seven moments of a real film with a depth camera: the photo, the distances (one step is 0.1 mm) and a small text file with the camera, the box around the mug, and the true pose.
- `out/refiner.pt`, `out/judge.pt`: our two trained networks, 2.5 MB each. We trained them with `train_pose.py`, only from drawings.
- `prepare_film.py` reads the whole film (366 pictures) into `film/`. `track_pose.py` and `test_pose.py` need it.

The brand names on the things belong to their owners. They are only in the pictures because the things stand on the table.
