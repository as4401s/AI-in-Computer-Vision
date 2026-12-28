# Data

| File | What it shows | Where it comes from | Licence |
|---|---|---|---|
| `results/medsam_*.jpg` | one slice of a CT scan with our box, the outline of the dataset (white) and the answer of MedSAM (green) | made by `medsam_box.py` from subject s1404 of the TotalSegmentator dataset v2.0.1, Jakob Wasserthal and others, University Hospital Basel, https://zenodo.org/records/10047263 | CC BY 4.0 |
| `results/whole_*.npz` | the names that the whole-body network gave to every voxel | made by `whole_body.py` from the same scan | same as this repository |
| `s1404/` | the CT scan and its outlines | TotalSegmentator dataset v2.0.1, see above; not stored here | CC BY 4.0 |
| `Task04_Hippocampus/` | 260 MRI scans with the outline of the hippocampus | Medical Segmentation Decathlon, Vanderbilt University Medical Center; fetched by `hippocampus.py`, not stored here | CC BY-SA 4.0 |
| `lidc.zip` | the outlines of four doctors for more than 1,000 CT scans | LIDC-IDRI, S. Armato and others, The Cancer Imaging Archive; fetched by `four_doctors.py`, not stored here | CC BY 3.0 |
| `net_*.pt` | the weights of our own small networks | made by `train.py`, not stored here | same as this repository |
| `model*.pt`, `metadata.json` | the whole-body network of the MONAI model zoo | fetched by `whole_body.py`, not stored here | Apache 2.0 |
