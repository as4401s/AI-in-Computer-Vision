# AI in Computer Vision 48: Medical AI in the hospital: DICOM, PACS, triage, FDA

Code for the forty-eighth video of the course. What does it take for an AI tool to move from a research paper into a hospital?

We build a new "colleague" for the night shift: one frozen eye (DINOv2) and two small heads. It answers three questions about a chest X-ray and draws the lungs and the heart. Then we let it travel: DICOM in, a result back, a list for the night, another hospital, and a chart that watches it.

## What the video covers
The pictures of a hospital, CheXNet and the radiologists, DICOM, PACS, worklist, HL7 and FHIR, de-identification, one eye with two heads, the heart ratio by hand, AUC as pairs, triage and the patient who sinks in the list, stroke, second reader (MASAI trial), measuring a spot in a kidney, external validation, shortcuts of a network, a chest tube that fools our own model, a prospective study, alarms for a rare disease, automation bias, federated learning by hand, FDA (510(k), De Novo), CE mark and the EU AI Act, and monitoring after the start.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/colleague.py` | **Our colleague.** Three answers for an X-ray, a map of the lungs and the heart, and the heart ratio. |
| `code/dicom_round_trip.py` | An X-ray as a DICOM file, the answer of the model, and a new DICOM file for the same patient. Also as FHIR and HL7. |
| `code/night_list.py` | 1,000 nights with 40 X-rays: who waits how long, with and without the colleague? |
| `code/look_at_groups.py` | The same model for patients with and without a chest tube. |
| `code/external_test.py` | One question, learned in one hospital and tested in another one. |
| `code/federated.py` | Four hospitals train one model, and no picture leaves its house. |
| `code/measure_spot.py` | The volume of a round spot in a kidney, slice by slice. |
| `code/monitor.py` | A chart with an alarm: does the model still work as on the first day? |
| `data/` | The trained heads, four X-rays, a small piece of a CT, and the saved numbers. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python. You don't need a graphics card. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python night_list.py
python look_at_groups.py
python external_test.py             # about 10 seconds
python federated.py                 # about 20 seconds
python monitor.py
pip install scipy pydicom
python measure_spot.py

# our colleague: 85 MB for DINOv2-small at the first start
python colleague.py ../data/xrays/heart_1.jpg
python colleague.py ../data/xrays/no_finding_1.jpg
python dicom_round_trip.py
```

## Expected output
The last digits can be a little different on another computer.

### `worked_examples.py`
```
How big is one CT scan?
-----------------------
one slice: 512 x 512 x 2 bytes = 0.5 megabytes
300 slices: 300 x 0.5 = 150 megabytes

The heart ratio
---------------
15 cm / 30 cm = 0.5   (above 0.5 means: too big)

The night list
--------------
number 28 waits for 27 x 5 = 135 minutes
pause and try: 12 pictures per hour, number 37 waits for 36 / 12 = 3 hours
question 1: from place 31 to place 1, 10 pictures per hour: 30 / 10 = 3 hours

Eleven minutes, for the brain
-----------------------------
11 x 1.9 million = 20.9 million nerve cells

When a disease is rare
----------------------
of 10 sick people, it finds 9
of 990 healthy people, 99 get a false alarm
right alarms: 9 / 108 = 8.3%
question 2: 10 of 40 alarms are real: 25%

Federated learning: the average of two hospitals
------------------------------------------------
(300 x 2 + 100 x 6) / 400 = 3.0
without the patients, it would be 4.0

AUC by hand: how often does the sick one get the higher number?
---------------------------------------------------------------
5 of 6 pairs are right: AUC = 0.83
```

### `colleague.py ../data/xrays/heart_1.jpg`
```
water around the lung    24%
air around the lung      3%
heart too big            77%
heart ratio: 246 / 384 pixels = 0.64
map.png shows the lungs and the heart
```

### `dicom_round_trip.py`
```
the same patient: CAT^WINSTON True
the same visit:   True
the result:       Heart too big: 0.77
the picture:      (512, 512, 3)

FHIR
{
  "resourceType": "Observation",
  "status": "preliminary",
  "code": {
    "text": "The heart is too big"
  },
  "subject": {
    "reference": "Patient/CAT-0048"
  },
  "valueQuantity": {
    "value": 0.77
  },
  "component": [
    {
      "code": {
        "text": "heart ratio"
      },
      "valueQuantity": {
        "value": 0.64
      }
    }
  ]
}

HL7
MSH|^~\&|COLLEAGUE|NIGHT|PACS|HOSPITAL|202612310302||ORU^R01|0048|P|2.5
PID|1||CAT-0048||CAT^WINSTON||20200401|
OBX|1|NM|HEART^The heart is too big||0.77||||||P
```

### `night_list.py`
```
it finds 75% of the patients with air, and marks 19% of the others
1000 nights, an urgent patient waits 98 minutes without the colleague, and 35 with it
found (76% of the nights): 100 -> 10 minutes
missed (24% of the nights): 95 -> 113 minutes
with the rule of one hour, the missed ones wait 57 minutes
```

### `look_at_groups.py`
```
everybody        561 X-rays with air: AUC 0.85, it finds 75%, waiting time 35 minutes
with a tube       44 X-rays with air: AUC 0.94, it finds 93%, waiting time 14 minutes
without a tube    50 X-rays with air: AUC 0.68, it finds 40%, waiting time 76 minutes
```

### `external_test.py`
```
learned from 2,236 X-rays of children
at home, 624 new children:      AUC 0.95
in the other hospital, 3,197 adults: AUC 0.61   (a coin gets 0.50)
a model that has learned there:       AUC 0.70
```

### `federated.py`
```
hospital 1, alone,   217 pictures: AUC 0.67
hospital 2, alone,   713 pictures: AUC 0.72
hospital 3, alone, 1,404 pictures: AUC 0.75
hospital 4, alone, 3,393 pictures: AUC 0.78
together, no picture leaves its house: AUC 0.79
all pictures in one place:             AUC 0.79
```

### `measure_spot.py`
```
slice  9:  1.67 square centimetres, together   0.7 millilitres
slice 10:  5.99 square centimetres, together   3.1 millilitres
slice 11:  7.91 square centimetres, together   6.2 millilitres
slice 12:  8.79 square centimetres, together   9.7 millilitres
slice 13:  8.71 square centimetres, together  13.2 millilitres
slice 14:  7.97 square centimetres, together  16.4 millilitres
slice 15:  5.51 square centimetres, together  18.6 millilitres
slice 16:  1.26 square centimetres, together  19.1 millilitres
```

### `monitor.py`
```
the first 30 days: 38.9 percent, and the spread is 4.2
the limit: 38.9 + 3 x 4.2 = 51.4 percent
day 1 to 60: 39.0 percent. Day 61 to 120: 58.1 percent
55 alarms, the first one on day 61
```

## How our colleague has learned
- The eye is DINOv2-small, and it stays frozen. An X-ray has 448 x 448 pixels, so there are 32 x 32 pieces with 384 numbers for each of them.
- The first head has learned from 5,727 X-rays of 2,926 patients, with the labels of the NIH data (Effusion, Pneumothorax, Cardiomegaly). The test has 2,525 X-rays of 1,253 other patients. The labels were made by a program from the written reports, so some of them are wrong.
- The second head has learned the lungs and the heart from the masks of CheXmask.
- The AUC in the test: 0.79 for the big heart, 0.78 for water around the lung, and 0.85 for air around the lung. Run `look_at_groups.py` before you believe the last one.
- For the 94 X-rays with air around the lung, we have looked for a chest tube ourselves.

## Sources
- X. Wang and others, "ChestX-ray8", CVPR 2017 (the NIH Clinical Center provided the X-rays)
- N. Gaggion and others, "CheXmask", Scientific Data 2024
- D. Kermany and others, "Identifying medical diagnoses and treatable diseases by image-based deep learning", Cell 2018
- L. Oakden-Rayner and others, "Hidden stratification causes clinically meaningful failures in machine learning for medical imaging", 2020
- J. Zech and others, "Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs", PLOS Medicine 2018
- M. Oquab and others, "DINOv2", 2023
