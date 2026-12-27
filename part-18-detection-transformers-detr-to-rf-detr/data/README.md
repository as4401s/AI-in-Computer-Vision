# Data

| File | What it shows | Where it comes from | Licence |
|---|---|---|---|
| `bottles.jpg` | three bottles on a belt | one picture of `bottle-detection.mp4`, Intel sample videos | CC BY 4.0 |
| `truth.json` | the labels of the three COCO photos below, and our own labels of the bottles | COCO val2017, COCO Consortium; own work | CC BY 4.0 |
| `street.jpg` | a crowded street | downloaded by the code: COCO val2017, photo 210273, by Tauno Tõhk | CC BY 2.0 |
| `luggage.jpg` | suitcases that stand close together | downloaded by the code: COCO val2017, photo 475678, by Britta Frahm | CC BY 2.0 |
| `zebras.jpg` | zebras, one in front of the other | downloaded by the code: COCO val2017, photo 218424, by David Berkowitz | CC BY 2.0 |

COCO128 (only for `queries.py` and `mini_detr.py`) is downloaded by the package ultralytics: the first 128 photos of COCO train2017. The labels have the licence CC BY 4.0, the photos keep the licences of their Flickr pages.

The networks were trained on COCO. Their weights are downloaded by the packages transformers and rfdetr (Apache 2.0).
