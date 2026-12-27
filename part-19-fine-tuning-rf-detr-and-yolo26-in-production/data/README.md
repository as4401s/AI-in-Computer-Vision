# Data

| File | What it shows | Where it comes from | Licence |
|---|---|---|---|
| `split.json` | which photos belong to which part, with their labels | our own split of the LOCO dataset (Logistics Objects in Context) by C. Mayershofer and others, Technical University of Munich | public domain (CC0 1.0) |
| `results/*.json` | the answers of our trained detectors, and all measured numbers | our own trainings | same as this repository |
| `results/augment.jpg` | four photos, and three new versions of them | LOCO dataset, changed by `augment.py` | public domain (CC0 1.0) |
| `loco/` | the photos of our split | downloaded by `get_photos.py` | public domain (CC0 1.0) |
| `loco-all-v1.json` | all labels of the dataset | downloaded by the code | public domain (CC0 1.0) |

`cow_leak.py` reads only the file names of the dataset Aerial Cows (CC BY 4.0), no photos.
