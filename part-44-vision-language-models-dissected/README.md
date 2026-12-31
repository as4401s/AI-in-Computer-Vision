# AI in Computer Vision 44: Vision-Language Models Dissected: SigLIP 2, Qwen2.5-VL and Molmo

Code for the forty-fourth video of the course. How can a model look at a picture and answer a question about it, with the answer pointing to exact pixels?

We take a vision-language model (VLM) apart: an eye (vision encoder), a bridge (projector) and a mouth (language model). We train a small one of our own, and we ask a real one, Qwen3-VL-2B.

## What the video covers
Pairs of pictures and sentences, contrastive learning, the softmax of CLIP and the pairwise sigmoid loss of SigLIP by hand, SigLIP 2, the projector, pixel shuffle, the Perceiver resampler of Flamingo, Qwen3-VL with all shapes, DeepStack, how a VLM is trained, one token after the other, attention, AnyRes, native resolution, multimodal RoPE, points, boxes and times as normal text (Qwen2.5-VL, Qwen3-VL, PaliGemma 2, Molmo), counting with points, hallucinations, and a parcel station.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand, with the SigLIP loss. Needs only NumPy. |
| `code/shelf_world.py` | A tiny warehouse that gives pictures: parcels in six colours and three shapes. |
| `code/mini_siglip.py` | **The loss of SigLIP:** two small encoders learn which picture belongs to which sentence. |
| `code/mini_vlm.py` | **Our own small VLM,** complete: vision encoder, connector with pixel shuffle, language model. |
| `code/grounded_vqa.py`, `code/grounded_vqa.ipynb` | Ask Qwen3-VL about a photo, and get a point or a box in pixels. As a script and as a notebook. |
| `code/short_version.py` | The same in a few lines, as the video shows it. |
| `code/where_it_looks.py` | The five best candidates for every token, and the part of the picture that the model looks at. |
| `code/small_print.py` | How small can print be, so that the model still reads it? |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. The trained small networks are in `data/out`, so you can start at once.

```
pip install -r ../../requirements.txt
python worked_examples.py
python mini_siglip.py table 8
python mini_vlm.py test
python mini_vlm.py show 7

# Qwen3-VL-2B: 4.3 GB at the first start, about 10 GB of memory
python grounded_vqa.py photo.jpg "What colour is the car?"
python grounded_vqa.py photo.jpg "the red car" --point
python grounded_vqa.py photo.jpg "car" --box
python short_version.py photo.jpg "the red car"
python where_it_looks.py photo.jpg "What colour is the car? Answer with one word."
python small_print.py

# train the small networks yourself, without a graphics card
python mini_siglip.py train 2400     # about two minutes
python mini_vlm.py train 5000        # about an hour
python mini_vlm.py more 4000
```

## Expected output
Times and the last digits are different on every computer.

### `worked_examples.py`
```
The race (CLIP): softmax of the scores 2, 1 and 0
-------------------------------------------------
e to the power of the scores [7.39 2.72 1.  ]   sum 11.11
divided by the sum           [67. 24.  9.] percent

Yes or no (SigLIP): the sigmoid
-------------------------------
score  0 -> 50 percent
score  2 -> 88 percent
score -4 -> 2 percent

The pairwise sigmoid loss of two pictures and two sentences
-----------------------------------------------------------
score x label [2. 1. 0. 3.]
loss per pair [0.13 0.31 0.69 0.05]   sum 1.18   divided by 2 pictures 0.59

At the beginning, SigLIP says no: score = 10 x dot product - 10
---------------------------------------------------------------
dot product 0 -> 0.005 percent yes
1,000 pictures and 1,000 sentences: 1000000 pairs, 1000 of them are right

Pause and try: a right pair with the score -1
---------------------------------------------
loss 1.31   (1 + e = 3.72 )

Patches and tokens
------------------
960 x 544 pixels in patches of 16 x 16: 60 x 34 = 2040 patches
2 x 2 patches become one token:         30 x 17 = 510 tokens
32 x 32 patches, packed 4 x 4:          8 x 8 = 64 tokens
AnyRes, four tiles and an overview:     5 x 24 x 24 = 2880 tokens
640 x 960 pixels, native resolution:    20 x 30 = 600 tokens

Pixel shuffle: four lists become one long list, nothing is lost
---------------------------------------------------------------
before (4, 4, 3)  after (4, 12)   same numbers: True

From 0..1000 to pixels
----------------------
point 444, 556 in a picture of 960 x 540: pixel 426, 300
point 250, 500 in a picture of 800 x 600: pixel 200, 300

Three numbers for every token (multimodal RoPE): time, row, column
------------------------------------------------------------------
this token                        [1, 3, 5]
its neighbour on the right        [1, 3, 6]
the one below                     [1, 4, 5]
the same place, one picture later [2, 3, 5]
```

### `mini_siglip.py table 8`
Every row is a new picture, and every column is a sentence. On the diagonal, they belong together.
```
yellow box   0.90 0.00 0.00 0.26 0.00 0.00 0.00 0.00
brown  box   0.00 0.95 0.00 0.00 0.07 0.00 0.00 0.00
blue   bag   0.00 0.00 0.93 0.00 0.00 0.00 0.01 0.01
yellow bag   0.02 0.00 0.00 0.97 0.00 0.00 0.01 0.00
brown  tube  0.00 0.01 0.00 0.00 0.96 0.00 0.00 0.02
green  tube  0.00 0.00 0.00 0.00 0.00 0.84 0.00 0.00
red    bag   0.00 0.00 0.00 0.00 0.00 0.00 0.94 0.00
blue   tube  0.00 0.00 0.00 0.00 0.00 0.05 0.00 0.86
472 of 480 new pictures find their own sentence
```

### `mini_vlm.py test`
```
vision encoder 638,208   connector 135,552   word table 6,720   language model 1,786,595
where  189 of 246 right
how     85 of  85 right
is      95 of 102 right
what    50 of  67 right
a point is 0.5 pixels away from the middle of the parcel (median)
```
The points are very exact, but in about one of four pictures, it points at a wrong parcel with the same colour or the same shape.

### `grounded_vqa.py`, with the highway of the video
````
python grounded_vqa.py road.jpg "the red vehicle" --point
```json
[
	{"point_2d": [444, 556], "label": "red vehicle"}
]
```
in pixels: [[426, 300]]
````

### `small_print.py`
```
digits  60 pixels high   10 of 10 right
digits  40 pixels high   10 of 10 right
digits  28 pixels high   10 of 10 right
digits  20 pixels high   10 of 10 right
digits  14 pixels high   10 of 10 right
digits  10 pixels high   10 of 10 right
digits   8 pixels high
digits   6 pixels high
digits   5 pixels high
```
With digits that are 4 pixels high, we got 2 of 10, and with 3 pixels 0 of 10. Then the model often answers 1234.

## What to remember
- Ask for the place, not only for the answer. If the words and the point don't fit together, don't believe the answer.
- Leave room for a "no". "What colour is the bus?" gave "there is no bus". With "Answer with one word", the same model said "red".
- Keep small print big enough, and ask one question after the other.

## Models and licences
- Qwen3-VL-2B-Instruct (Alibaba): Apache License 2.0
- SigLIP 2 (Google), used for the numbers in the video: Apache License 2.0
- Our own small networks and the pictures of parcels: same licence as this repository
- Where the pictures of the video come from: see `data/README.md`

## Sources
- Zhai and others, Sigmoid Loss for Language Image Pre-Training, ICCV 2023: https://arxiv.org/abs/2303.15343
- Tschannen and others, SigLIP 2, 2025: https://arxiv.org/abs/2502.14786
- Radford and others, CLIP, 2021: https://arxiv.org/abs/2103.00020
- Bai and others, Qwen2.5-VL Technical Report, 2025: https://arxiv.org/abs/2502.13923
- Qwen3-VL Technical Report, 2025: https://arxiv.org/abs/2511.21631
- Deitke and others, Molmo and PixMo, CVPR 2025: https://arxiv.org/abs/2409.17146
- PaliGemma 2, 2024: https://arxiv.org/abs/2412.03555
- Alayrac and others, Flamingo, 2022: https://arxiv.org/abs/2204.14198
