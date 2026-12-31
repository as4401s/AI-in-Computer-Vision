# Data of part 46

| File | What it is | Where it comes from |
|---|---|---|
| `parcels/*.jpg`, `parcels.json` | 1,532 pictures of parcels with a crushed corner, a hole, a wet spot, or nothing: 1,332 for the training and 200 for the test. The boxes are from 0 to 1: left, top, right, bottom | Our own 3D scene. All names and addresses are invented |
| `cells/*.jpg`, `cells.json` | 344 pictures of blood under the microscope with one white blood cell: 284 for the training and 60 for the test | BCCD dataset, MIT License (`cells/LICENSE`), https://github.com/Shenggan/BCCD_Dataset. We took the pictures with exactly one white blood cell |
| `out/*/adapter_model.safetensors` | Our trained notes: 2,545,152 numbers each | Trained by us with `train_adapter.py` |
| `out/*/loss.json` | The loss of every step: first the numbers, then the words | The same training |

The kinds of damage in `parcels.json`: 0 none, 1 crushed corner, 2 hole, 3 wet spot.
