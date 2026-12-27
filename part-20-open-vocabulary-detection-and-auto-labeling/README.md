# AI in Computer Vision 20: Open-Vocabulary Detection and Zero-Shot Auto-Labeling

Code for the twentieth video of the course. We write "a blue mug", and a detector draws a box around it, without any training. We look inside Grounding DINO, compare it with OWLv2, YOLO-World and Florence-2, and let three of them label photos for us. A label counts only if at least two of the three detectors agree.

## What the video covers
Open vocabulary, text prompts and CLIP, the dot product by hand, the feature enhancer and the language-guided query selection of Grounding DINO, YOLO-World with RepVL-PAN, OWLv2 and self-training, Florence-2 with its words for places, zero-shot auto-labelling, a consensus filter, and an honest test: how many automatic labels are right?

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. Needs only NumPy. |
| `code/open_tools.py` | Grounding DINO, OWLv2 and YOLO-World behind one simple call: a photo and a list of phrases go in, boxes come out. |
| `code/ask.py` | Asks all three detectors for anything you write. |
| `code/look_inside.py` | The parts of Grounding DINO, and the 900 places that the words choose in a photo. |
| `code/florence.py` | Florence-2 describes a photo, and answers with a box made of words. |
| `code/speed.py` | How long one photo takes, and why YOLO-World is fast. |
| `code/auto_label.py` | The auto-labeller: a folder with photos and a list of phrases go in, label files in the YOLO format come out. |
| `code/consensus.py` | The consensus filter: at least two of three detectors must agree. |
| `code/check_labels.py` | Compares the automatic labels with the labels of people. |
| `code/get_table_photos.py` | Fetches the 85 photos of COCO for our test. |
| `data/results/` | The stored answers of the three detectors, and a few pictures with boxes. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
pip install git+https://github.com/ultralytics/CLIP.git
python code/worked_examples.py
python code/consensus.py
python code/check_labels.py
python code/ask.py
python code/ask.py my_photo.jpg "a blue mug" "a wooden spoon"
python code/look_inside.py
python code/florence.py
python code/auto_label.py
python code/auto_label.py my_folder "a cup" "a wooden spoon"
```

- `worked_examples.py`, `consensus.py` and `check_labels.py` work at once: the answers of the detectors are stored in `data/results`.
- In the first run, the other scripts fetch the networks: Grounding DINO 690 MB, OWLv2 620 MB, YOLO-World 25 MB and its text encoder 340 MB, Florence-2 460 MB.
- Everything runs on a normal processor. It is slow, but it works: about 12 seconds for one photo and all three detectors on two processor cores.
- `auto_label.py` stores its answers again and again. You can stop it, and go on later.

## Before you trust automatic labels
Label about 50 photos by hand, compare them with the automatic labels (`check_labels.py` shows how), and only then let the detectors work through all the others. In our test, 60 of 100 labels are right for things on a table, and only 38 of 100 for the special things in a warehouse. And adjectives such as "damaged" are almost ignored.

## Licence of the networks
The code in this folder is our own. Grounding DINO and OWLv2 have the licence Apache 2.0, CLIP and Florence-2 have the MIT License. YOLO-World comes with the package ultralytics, and this has the licence AGPL-3.0: if you use it in a product, read this licence first. The weights are not stored in this repository.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
1. A thing in the photo and two words, compared with the dot product
   a mug      0.8 x 0.9 + 0.6 x 0.4 = 0.72 + 0.24 = 0.96
   a spoon    0.8 x 0.1 + 0.6 x 1.0 = 0.08 + 0.60 = 0.68
2. Pause and try: a cat or a dog?
   a cat      0.60 + 0.00 = 0.60
   a dog      0.30 + 0.72 = 1.02
3. The words choose the places: 4 places, 2 word pieces, the best 2 places win
   largest value of each place: [0.7 0.2 0.9 0.4]   chosen places: [3 1]
4. The dimmer of YOLO-World: a place with the strength 10 and three words
   place A: largest 2, sigmoid 0.88, new strength 8.8
   place B: largest -1, sigmoid 0.27, new strength 2.7
5. A box as four words of Florence-2: a photo with 640 x 480 pixels
   [320 120 480 360] -> <loc_500> <loc_250> <loc_750> <loc_750>
6. The price of labels: 10,523 boxes, 10 seconds each
   105,230 seconds = 29 hours
7. Consensus: three detectors, at least two votes
   box: [100. 100. 204. 200.]   certainty: 0.63
```

### `consensus.py`
```
Three detectors give 2 1 and 2 answers
   label: [100.0, 100.0, 204.0, 200.0, 0.633, 0]
```

### `check_labels.py`
```
Things on a table (COCO): 85 photos, 526 objects with a label from a person
   GroundingDINO      763 labels   right  29 %   objects found  43 %
   OWL                763 labels   right  38 %   objects found  56 %
   YOLOWorld          802 labels   right  34 %   objects found  52 %
   at least 2 of 3    440 labels   right  60 %   objects found  50 %
   at least 3 of 3    182 labels   right  76 %   objects found  26 %
   two votes, right / found: a cup 67 / 43, a bowl 69 / 68, a bottle 82 / 66, a spoon 42 / 49, a fork 71 / 63, a knife 75 / 30, a banana 64 / 47, an apple 17 / 26, an orange 42 / 30
Warehouse (LOCO): 300 photos, 10,523 objects with a label from a person
   GroundingDINO    2,816 labels   right  17 %   objects found   5 %
   OWL              8,067 labels   right  14 %   objects found  11 %
   YOLOWorld          173 labels   right  10 %   objects found   0 %
   at least 2 of 3    928 labels   right  38 %   objects found   3 %
   at least 3 of 3     28 labels   right  39 %   objects found   0 %
   two votes, right / found: a wooden pallet 58 / 2, a plastic crate 29 / 6, a wire mesh container 53 / 12, a pallet jack 17 / 0, a forklift 26 / 42
```

### `ask.py`
```
Grounding DINO: 4 answers in 10.17 seconds
   an apple                     0.54   box   328   104   551   317
   a green pear                 0.52   box   655    23   928   420
   an apple                     0.34   box   174    51   368   254
   a green pear                 0.33   box   212   269   679   642
OWLv2: 4 answers in 7.85 seconds
   a green pear                 0.70   box   658    22   920   420
   an apple                     0.69   box   329   106   550   322
   a green pear                 0.68   box   216   272   672   642
   an apple                     0.64   box   175    49   371   254
YOLO-World: 4 answers in 0.44 seconds
   an apple                     0.78   box   216   273   666   643
   an apple                     0.75   box   659    32   923   420
   an apple                     0.70   box   328   109   548   319
   an apple                     0.67   box   173    55   374   258
```

### `look_inside.py`
```
Grounding DINO tiny: 172,250,626 parameters
   image backbone (Swin-T)        27,522,042
   text backbone (BERT)          108,891,648
   feature enhancer, 6 layers     21,905,664
   decoder, 6 layers              11,187,460
"an apple": photo (800, 1195) -> (19947, 256), text -> (5, 256)
   19,947 places, 709 of the 900 queries come from the finest map; best certainty 0.55
"a green pear": photo (800, 1195) -> (19947, 256), text -> (6, 256)
   19,947 places, 724 of the 900 queries come from the finest map; best certainty 0.59
```

### `florence.py`
```
231,443,968 parameters
<CAPTION> 
   words:  </s><s>Three pears and an apple on a wooden table.</s>
   answer: Three pears and an apple on a wooden table.
<DETAILED_CAPTION> 
   words:  </s><s>The image shows three pears and an apple sitting on top of a wooden table. The pears are a light green color and the apple is a bright red. The table is a warm brown color and there are a few other objects in the background.</s>
   answer: The image shows three pears and an apple sitting on top of a wooden table. The pears are a light green color and the apple is a bright red. The table is a warm brown color and there are a few other objects in the background.
<OPEN_VOCABULARY_DETECTION> a green pear
   words:  </s><s>a green pear<loc_210><loc_399><loc_662><loc_937></s>
   answer: {'bboxes': [[215, 273, 678, 642]], 'bboxes_labels': ['a green pear'], 'polygons': [], 'polygons_labels': []}
```

### `speed.py`
```
Grounding DINO  7.35 seconds for a photo
OWLv2           4.67 seconds for a photo

YOLO-World      0.54 seconds for a photo
YOLO-World      1.78 seconds to read the words, only once
```

### `auto_label.py`
```
Grounding DINO  85 photos, 0.00 seconds for a new one
OWLv2           85 photos, 0.00 seconds for a new one
YOLO-World      85 photos, 0.00 seconds for a new one
440 labels for 85 photos in data/auto_labels/table
```

## Papers and documentation
- S. Liu and others, Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection, 2023
- L. H. Li and others, Grounded Language-Image Pre-training (GLIP), 2021
- A. Radford and others, Learning Transferable Visual Models From Natural Language Supervision (CLIP), 2021
- M. Minderer and others, Scaling Open-Vocabulary Object Detection (OWLv2), 2023
- T. Cheng and others, YOLO-World: Real-Time Open-Vocabulary Object Detection, 2024
- B. Xiao and others, Florence-2: Advancing a Unified Representation for a Variety of Vision Tasks, 2023
