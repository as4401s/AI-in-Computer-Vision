# Data

| File | What it shows | Where it comes from | Licence |
|---|---|---|---|
| `pears.jpg` | two apples and two pears | photo by Laura Bittner, from Open Images V7 | CC BY 2.0 |
| `table.json` | which 85 photos of COCO val2017 we use, and the labels of people for nine names | COCO, T.-Y. Lin and others | annotations CC BY 4.0 |
| `warehouse.json` | the labels of people for our 300 warehouse photos | LOCO dataset by C. Mayershofer and others, Technical University of Munich | public domain (CC0 1.0) |
| `results/table_*.json`, `results/warehouse_*.json` | the answers of the three detectors | our own tests | same as this repository |
| `results/ask_*.jpg`, `results/queries_*.jpg` | `pears.jpg` with boxes and with the 900 chosen places | made by our scripts from the photo above | CC BY 2.0 |
| `table/`, `auto_labels/` | photos and automatic labels | made by `auto_label.py`, not stored here | photos: see COCO |
