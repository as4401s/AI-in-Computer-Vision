# Data

| File | What it shows | Where it comes from | Licence |
|---|---|---|---|
| `street.jpg` | a car park with cars and two people; we made three faces unreadable | "Heart of Carolina 2014" by FoodBankCENC.org, from Open Images V7, https://www.flickr.com/photos/foodbankcenc/16215023851 | CC BY 2.0 |
| `firefighters.jpg` | firefighters and a burning car | "sad scene !" by citro25bye, from Open Images V7, https://www.flickr.com/photos/22804591@N04/6517714705 | CC BY 2.0 |
| `results/semantic.jpg`, `results/instance.jpg`, `results/panoptic.jpg` | `street.jpg` with the answers of the three networks | made by `street.py` | CC BY 2.0 |
| `results/nuclei.jpg` | cell nuclei and the answers of our U-Net | made by `check_unet.py` from BBBC039 | public domain (CC0 1.0) |
| `results/*.npz`, `results/panoptic.json`, `results/panoptic_ids.png` | the stored numbers behind the pictures | made by `street.py` and `masked_attention.py` | same as this repository |
| `bbbc039/` | 200 microscope photos of cell nuclei with outlines | image set BBBC039v1 (Caicedo and others, 2018) of the Broad Bioimage Benchmark Collection; fetched by `train_unet.py`, not stored here | public domain (CC0 1.0) |
| `coco/` | 100 photos of COCO val2017 and their panoptic masks | fetched by `panoptic_coco.py`, not stored here | annotations CC BY 4.0; photos: see COCO |
| `unet_*.pt` | the weights of our three small networks | made by `train_unet.py`, not stored here | same as this repository |
