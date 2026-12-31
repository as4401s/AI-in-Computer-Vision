# Data of part 45

| File | What it is | Where it comes from |
|---|---|---|
| `labels/*.jpg` | Five photos of shipping labels: flat, and crumpled more and more | Our own 3D scene. All names and addresses are invented |
| `out/digit_reader.pt`, `out/end_to_end.pt` | Our two small readers | Trained by us with `two_readers.py train` |

The training needs no data files: `crumpled_labels.py` draws the labels while the networks learn.

The pictures in the video:

- The manual: Applications Manual for the Revised NIOSH Lifting Equation, National Institute for Occupational Safety and Health, public domain, https://stacks.cdc.gov/view/cdc/110725/cdc_110725_DS1.pdf
- The blueprint: Foundation Plan, Kitchen and Warehouse, Tuolumne Meadows. Courtesy U.S. National Parks, public domain, https://npgallery.nps.gov/YOSE/AssetDetail/73619edb-207e-41c5-a291-755f092579c8
- The CT slice: TotalSegmentator dataset, University Hospital Basel (CC BY 4.0). It is in the folder of part 33
- The dose report is invented
