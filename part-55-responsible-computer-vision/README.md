# AI in Computer Vision 55: Responsible computer vision: faces, fairness, tricks and a look inside

Code for the fifty-fifth video of the course. When should a camera that can recognise us be allowed to, and how do we check it is fair and safe?

A new bridge may only open when the inspector has ticked every box of her checklist. So in this video, we are the inspector, and we write the checklist for a camera: May it? Is it fair? Is it safe? And where does it look?

## What the video covers
Face recognition (one against one, one against many, and what false alarms mean in a station), GDPR, the laws of some American states, the EU AI Act with its risk classes, consent and dataset licences, privacy by design, bias (Gender Shades, and our own report for every group), adversarial examples and stickers, deepfakes, provenance (C2PA) and watermarks, Grad-CAM and its limits, model cards, red teaming, safety cases, and energy. At the end, we inspect a small network that looks at X-rays.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/faces.py` | Two hundred painted faces: how often does a program say a wrong name? |
| `code/subgroup_report.py` | **The subgroup report.** One line for every group, and how sure we can be. |
| `code/tiny_change.py` | **A tiny adversarial change** (FGSM), compared with a random change of the same size. Only for testing your own networks. |
| `code/gradcam.py` | **Grad-CAM**: where did the network look? |
| `code/provenance.py` | A seal on a photo: fingerprint, signature, and a chain of changes. |
| `code/watermark.py` | An invisible mark inside the pixels, and how strong it is. |
| `code/train_hearts.py` | Trains the small X-ray network (and the repaired one). |
| `code/test_hearts.py` | Grainy pictures: what does the network still find? |
| `data/answers.csv` | The answers of our X-ray network: sex, age, view, truth, answer. One line per picture, no names. |
| `data/faces.npz` | 200 faces from old paintings, and the same ones through a bad camera. |
| `data/parking.jpg` | The photo for the seal and the mark. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py

pip install opencv-python pandas cryptography pillow
python subgroup_report.py
python provenance.py
python watermark.py
python faces.py                    # needs face_recognition_sface_2021dec.onnx from the OpenCV model zoo, in the folder data

# with real photos: download ImageNette from fast.ai (imagenette2-320.tgz, 340 MB) and unpack it
pip install torch torchvision
python tiny_change.py path/to/imagenette2-320
python gradcam.py path/to/imagenette2-320/val/n02102040/ILSVRC2012_val_00023440.JPEG
python gradcam.py path/to/imagenette2-320/val/n02102040/ILSVRC2012_val_00023440.JPEG hen

# train the X-ray network on your own (about half an hour for each one).
# The X-rays are ChestX-ray14 of the NIH Clinical Center, resized to 320 x 320 and saved as grey .jpg files
python train_hearts.py folder/with/xrays Data_Entry_2017.csv 0
python train_hearts.py folder/with/xrays Data_Entry_2017.csv 0 rough
python test_hearts.py folder/with/xrays
```

## Expected output
`python subgroup_report.py`
```
the limit: 0.42

group          pictures    enlarged hearts found    false alarms
everybody          1497         87%  (84% to 89%)         17%  (15% to 19%)
women               813         87%  (83% to 90%)         20%  (17% to 24%)
men                 684         87%  (82% to 91%)         13%  (10% to 16%)
under 40            496         84%  (78% to 90%)         15%  (12% to 19%)
40 to 59            717         89%  (86% to 93%)         16%  (13% to 20%)
60 and older        284         84%  (77% to 90%)         20%  (15% to 26%)
standing            915         86%  (82% to 90%)         12%  (10% to 15%)
in bed              582         88%  (83% to 92%)         24%  (20% to 29%)
```

`python faces.py`
```
faces that were not found at all by the camera: 6
limit   on the list: recognised   not on the list: gets a wrong name
0.363             186 of 200                      144 of 200
0.400             183 of 200                      100 of 200
0.450             178 of 200                       34 of 200
0.500             172 of 200                        7 of 200
0.550             156 of 200                        1 of 200
19,900 pairs of different people, and 1,132 of them look like the same person
```
Four of the six faces that weren't found are Korean portraits, and there are only five of them in the whole list. So always look at the groups one by one.

`python tiny_change.py path/to/imagenette2-320`
```
491 photos
no change                            78.6% right
1 of 255, in the worst direction      8.8% right
1 of 255, random                     78.8% right
2 of 255, in the worst direction      3.9% right
2 of 255, random                     78.4% right
4 of 255, in the worst direction      2.9% right
4 of 255, random                     78.2% right
8 of 255, in the worst direction      3.5% right
8 of 255, random                     74.3% right
```

`python gradcam.py ...`
```
the best answers: English springer 46%, Welsh springer spaniel 14%
heat map for: English springer
```
And then the 7 x 7 map. With the word `hen`, the highest numbers move to the lower left, where the hen is.

`python provenance.py`
```
fingerprint: dcb0f5565cc6630d ...
signature:   c0a03ff26446d0c1 ...
the photo from the camera: fine

one pixel changed: 35366e63e94cb72a ...
the check says: this isn't the picture that was signed

made brighter, and signed again: fine
   camera: taken
   photo program: made brighter
somebody changes the entry: entry 2: the signature is wrong
```

`python watermark.py`
```
the biggest change: 2 of 255 grey levels
without the mark:          -0.2
with the mark:             92.2
with the wrong key:         1.5
saved as JPEG, 90 %:       87.5
saved as JPEG, 70 %:       82.8
saved as JPEG, 50 %:       78.8
saved as JPEG, 30 %:       73.6
half as big, and back:     84.4
only the middle part:      47.6
strongly blurred:           6.9
```

`python test_hearts.py folder/with/xrays`
```
the first network      grain  0:  87% of the enlarged hearts found,  17% false alarms
the first network      grain 10:  68% of the enlarged hearts found,  15% false alarms
the first network      grain 20:  22% of the enlarged hearts found,   3% false alarms
the repaired network   grain  0:  87% of the enlarged hearts found,  15% false alarms
the repaired network   grain 10:  85% of the enlarged hearts found,  16% false alarms
the repaired network   grain 20:  82% of the enlarged hearts found,  16% false alarms
```

## Data and licences
| What | From | Licence |
|---|---|---|
| Painted faces | The Metropolitan Museum of Art, Cleveland Museum of Art (Open Access) | CC0 |
| SFace, face recognition | OpenCV model zoo | Apache 2.0 |
| Photos for the tiny change and Grad-CAM | ImageNette, fast.ai | Apache 2.0 |
| ResNet-18 | torchvision | BSD 3-Clause |
| X-rays and their table | NIH Clinical Center, ChestX-ray14 | free to use, with the source and the paper (Wang and others, CVPR 2017) |
| `data/parking.jpg` | OpenDroneMap sample data | CC0 |

## Reading list
- Buolamwini and Gebru, Gender Shades, FAT* 2018
- Goodfellow and others, Explaining and Harnessing Adversarial Examples, ICLR 2015
- Selvaraju and others, Grad-CAM, ICCV 2017
- Adebayo and others, Sanity Checks for Saliency Maps, NeurIPS 2018
- Mitchell and others, Model Cards for Model Reporting, FAT* 2019
- Eykholt and others, Robust Physical-World Attacks on Deep Learning Visual Classification, CVPR 2018
- Luccioni and others, Power Hungry Processing, FAccT 2024
