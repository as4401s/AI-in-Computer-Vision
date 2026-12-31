# Data of part 48

| File | What it is | Where it comes from |
|---|---|---|
| `xrays/*.jpg` | Four chest X-rays (00003598_002, 00023156_005, 00021896_004, 00000715_001), made smaller to 640 x 640 | NIH ChestX-ray14, NIH Clinical Center, https://nihcc.app.box.com/v/ChestXray-NIHCC. No restrictions; please cite Wang and others, CVPR 2017 |
| `heads.pt` | The two trained heads of our colleague | Trained by us, on NIH ChestX-ray14 and the masks of CheXmask (CC BY 4.0) |
| `eye_numbers.npz` | 768 numbers of DINOv2-small for 8,252 X-rays of the NIH and 2,860 X-rays of children, with the answers and the groups for training and test | Calculated by us from NIH ChestX-ray14, and from the chest X-rays of Kermany and others (CC BY 4.0) |
| `air_scores.json` | For 2,525 X-rays of the test: the score of our colleague for "air around the lung", the label, and which of them show a chest tube | Our own model and our own count |
| `marked_per_day.json` | Percent of marked patients on 120 days | Real answers of our model. The new software of the machine is simulated with a sharpening filter |
| `kidney.npz` | A small piece of a CT with 16 slices | Pseudo-PHI-DICOM-Data, The Cancer Imaging Archive (CC BY 4.0): Rutherford and others, 2021. We have cut out the kidney |

DINOv2-small is downloaded by the code: Meta, Apache License 2.0.
