# Data of part 49

| File | What it is | Where it comes from |
|---|---|---|
| `parcel.jpg` | A parcel label with an invented name and address | Drawn by `code/labels.py` |
| `tote.jpg`, `tote.json` | A real box with 22 things in it, half as big as the original, and the outlines that people have drawn (picture 0QO3KS9JEF, set "mix-object-tote") | ARMBench, Amazon, CC BY 4.0: Mitash and others, 2023, https://arxiv.org/abs/2303.16382 |
| `cupnet.pt` | Our small network for the grasp point, 57,049 numbers | Trained by us on 900 simulated boxes, `code/bin_picking.py train 900 1600` |
| `damage_scores.npz` | For 1,028 products: three runs of our damage check, and the truth | Calculated by us from ARMBench (CC BY 4.0), `code/damage_check.py train` |

The models are downloaded by the code: SAM 2.1 small and DINOv2-small, both from Meta, Apache License 2.0. The barcode reader is ZXing-C++ and the program for printed letters is Tesseract, both Apache License 2.0.

To calculate the damage check again, you need the defect pictures of ARMBench (https://huggingface.co/datasets/amazon/armbench-defect-image). We made them smaller to 612 x 512 pixels and put all small description files together into one `labels.json`: {name of the picture: {"label": "nominal" or "package_defect" or "multi_pick"}}. We used all products with a defect in the first 7,949 pictures (328), and 700 good ones.
