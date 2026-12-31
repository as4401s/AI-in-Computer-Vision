# AI in Computer Vision 46: Fine-tuning Vision-Language Models: LoRA and QLoRA

Code for the forty-sixth video of the course. How do you teach a big vision-language model your own inspection task on one GPU?

We ask a small model where the damage of a parcel is, and it answers with a restaurant menu. So we build our own examples, put small notes next to the frozen model (LoRA), print the model with four bits (NF4), and train. Then we test it honestly.

## What the video covers
Our task as JSON, 200 tests before the training, a parcel station that makes its own examples, boxes in numbers from 0 to 99, conversations with several questions, a loss that counts only the answers, 16 bytes for every number, LoRA, low rank by hand, the formula, where the notes go, a frozen eye that looks only once, four bits, NF4 and the bell curve, double quantisation, 28 GB that become 3.6 GB, QLoRA, bitsandbytes and PEFT, a first training that learns the words but not the places, a second one that learns both, output validity, IoU, POPE and hallucinations, a training without good parcels, the limits, white blood cells with new notes, and a parcel station.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | **Start here.** Every small number that the video calculates by hand. Needs only NumPy. |
| `code/four_bits.py` | NF4 and double quantisation, step by step, and the error in a real layer. |
| `code/parcels.py` | The examples: boxes, points and yes or no questions as conversations, and what counts in the loss. |
| `code/train_adapter.py` | **QLoRA:** a frozen model with four bits, and small notes that learn. Also our first try, the mistake with damaged parcels only, and the blood cells. |
| `code/test_model.py` | Validity, IoU, false alarms and POPE on 200 parcels that the model has never seen. Or ask your own question. |
| `code/fine_tune.ipynb` | The whole way as a notebook, with a short training. |
| `data/out/` | Our four trained sets of notes, 10 MB each: `parcels`, `first_try`, `only_damaged`, `cells`. |

## How to run
Use a laptop or desktop with Python, or a free online notebook such as Google Colab. Open a terminal in the folder `code`. A graphics card helps, but you don't need one.

```
pip install -r ../../requirements.txt
python worked_examples.py
python four_bits.py
python four_bits.py real            # a real layer, downloads the model: 0.5 GB
python parcels.py

# our trained notes: 200 parcels, about 10 minutes without a graphics card
python test_model.py
python test_model.py first_try
python test_model.py cells
python test_model.py ask ../data/parcels/00023.jpg
python test_model.py ask ../data/parcels/00023.jpg "Point to the address label."
python test_model.py none                # the model before the training

# train your own notes
python train_adapter.py --steps 40       # two minutes, only to see if everything works
python train_adapter.py                  # 2,400 steps, almost three hours on our computer without a graphics card
python train_adapter.py --task cells     # 35 minutes, and 17 minutes for the eye
python test_model.py parcels_mine
```

## Expected output
Times and the last digits are different on every computer. The box of a wet spot can move by one or two, and one or two answers can change, because other processors round the 4-bit and 16-bit numbers in another way.

### `worked_examples.py`
```

A box in numbers from 0 to 99: the pixel, divided by the size of the picture, times 100
---------------------------------------------------------------------------------------
pixel 303 of 512: 303 / 512 x 100 = 59.2  ->  59
pixel 128 of 512: 128 / 512 x 100 = 25.0  ->  25

Training all numbers of a model: 16 bytes for each one
------------------------------------------------------
the number itself 4 bytes + its gradient 4 bytes + the memory of the optimizer 8 bytes = 16 bytes
2 billion numbers x 16 bytes = 32 GB

Low rank: two thin tables make a big one
----------------------------------------
B (stands) x A (lies):
[[3 0 1 2]
 [6 0 2 4]
 [0 0 0 0]
 [3 0 1 2]]
numbers in the thin tables: 8   numbers in the big one: 16   rank: 1
two pairs, added: rank 2
[[ 3  0  1  2]
 [ 7  2  2  3]
 [ 2  4  0 -2]
 [ 4  2  1  1]]

LoRA for one real table of our model, 576 x 576, rank 8
-------------------------------------------------------
the big table: 331776   the note: 8 x 576 + 8 x 576 = 9216   that is 36 times less
pause and try, 100 rows, 50 columns, rank 2: 300 instead of 5000
question 1, 200 rows, 200 columns, rank 4: 1600
one layer with seven tables: 81408   thirty layers: 2442240   the bridge 12,288 -> 576: 102912
together: 2,545,152 numbers in 211 notes = 1.0% of the model

The formula y = W x + s B A x
-----------------------------
at the beginning, B is zero, so the note says nothing: True

Four bits
---------
4 bits can be on or off in 16 ways.  32 bits / 64 numbers = 0.5 bits more for every number, because of the scale
pause and try, 4 billion numbers with 4 bits: 2.0 GB
question 2, 8 billion numbers with 4 bits: 4.0 GB

Intersection over union: two boxes, 20 wide and 20 high, and ours is 5 too far to the right
-------------------------------------------------------------------------------------------
overlap 15 x 20 = 300   both together 400 + 400 - 300 = 500   IoU = 0.6

POPE: half of the right answers are yes, half are no
----------------------------------------------------
question 3, a model that always says yes is right in 50%
```

### `four_bits.py`
```
weights            [ 0.02 -0.3   0.11  0.05]
scale (the largest) 0.3
weights / scale    [ 0.07 -1.    0.37  0.17]
nearest NF4 value  [ 0.08 -1.    0.34  0.16]   at place [ 8  0 11  9]
back again         [ 0.024 -0.3    0.101  0.048]
bits per weight: 4 + 32/64 = 4.5   with double quantisation 4 + 8/64 + 32/(64 x 256) = 4.127
our small model, language part   32 bits   0.5 GB   16 bits   0.3 GB   NF4 0.07 GB
a model with 2 billion numbers   32 bits   8.0 GB   16 bits   4.0 GB   NF4 1.03 GB
a model with 7 billion numbers   32 bits  28.0 GB   16 bits  14.0 GB   NF4 3.61 GB
```

### `four_bits.py real`
```
the connector: (576, 12288) = 7077888 numbers, average -0.0 spread 0.0239
16 equal steps   average error 10.10 % of the spread
NF4              average error  9.21 % of the spread
NF4, double      average error  9.21 % of the spread
memory: 32 bits 28.3 MB, 4 bits with double quantisation 3.7 MB
```

### `test_model.py`
| 200 new parcels | before | first try | our notes | only damaged parcels |
|---|---|---|---|---|
| Valid answers | 0 | 200 | 200 | 199 |
| The right kind | 0 % | 94 % | 97 % | 74 % |
| Average IoU | 0.00 | 0.10 | 0.60 | 0.33 |
| IoU of 0.5 or more | 0 % | 7 % | 75 % | 24 % |
| False alarms, of 51 good parcels | - | 2 | 1 | 51 |
| POPE, 750 yes or no questions | 45 % | 86 % | 84 % | 84 % |
| Training | - | 480 steps, 23 minutes | 2,400 steps, 169 minutes | 800 steps, 62 minutes |

These are the numbers of the video, where the eye worked with 32 bits. The script lets the eye work with 16 bits if your computer can do that fast. Then our notes gave this:
```
valid answers        200 of 200
the right kind       96.0%
average IoU          0.60      IoU of 0.5 or more: 77%
false alarms         4 of 51 good parcels
missed damage        4 of 149 damaged parcels
yes or no (POPE)     84.1% of 750 questions right, the model says yes in 45%

some answers:
    00015.jpg  right: {"damage": "wet spot", "box": [37, 29, 51, 36]}
               said:  {"damage": "wet spot", "box": [38, 28, 51, 35]}
    00023.jpg  right: {"damage": "wet spot", "box": [37, 58, 52, 73]}
               said:  {"damage": "wet spot", "box": [38, 59, 54, 76]}
    00043.jpg  right: {"damage": "crushed corner", "box": [60, 28, 85, 60]}
               said:  {"damage": "crushed corner", "box": [61, 28, 86, 58]}
    00050.jpg  right: {"damage": "wet spot", "box": [24, 24, 54, 36]}
               said:  {"damage": "wet spot", "box": [30, 26, 54, 38]}
    00060.jpg  right: {"damage": "none"}
               said:  {"damage": "none"}
    00069.jpg  right: {"damage": "none"}
               said:  {"damage": "none"}
```
With all 32 bits in the frozen model and the same notes, the average IoU is 0.59. So the four bits cost us nothing.

### `test_model.py ask`
```
$ python test_model.py ask ../data/parcels/00023.jpg
{"damage": "wet spot", "box": [38, 59, 54, 76]}

$ python test_model.py ask ../data/parcels/00023.jpg "Point to the address label."
{"point": [28, 43]}

$ python test_model.py ask ../data/parcels/00183.jpg "Is there a red sticker in the picture?"
No.
```
There is no red sticker in this picture. Before the training, the model said: "Yes, there is a red sticker in the picture."

### `test_model.py cells`
```
white blood cells: average IoU 0.56, IoU of 0.5 or more in 41 of 60 pictures
```
In the video it's 42 of 60, with 32 bits in the eye. This is only a small exercise with one public dataset, and nothing for a hospital.

## What to remember
- Look at the boxes, and not only at the loss. Our first model gave 57 crushed corners exactly the same four numbers.
- Ask for many places in every conversation, and let the numbers count more than the words.
- Show the model what is normal, too. Without good parcels in the training, every parcel is broken.
- A valid form is not a right answer. Count the form, the place, and the yes too often, one after the other.

## Models, data and licences
- SmolVLM-256M-Instruct (Hugging Face): Apache License 2.0. Not in this folder, it is downloaded at the first start
- bitsandbytes: MIT License. PEFT and Transformers: Apache License 2.0
- Blood cells: BCCD dataset, MIT License, see `data/README.md`
- The parcels and our notes: same licence as this repository

## Sources
- Dettmers and others, QLoRA: Efficient Finetuning of Quantized LLMs, NeurIPS 2023: https://arxiv.org/abs/2305.14314
- Hu and others, LoRA: Low-Rank Adaptation of Large Language Models, ICLR 2022: https://arxiv.org/abs/2106.09685
- Li and others, Evaluating Object Hallucination in Large Vision-Language Models (POPE), EMNLP 2023: https://arxiv.org/abs/2305.10355
- Marafioti and others, SmolVLM, 2025: https://arxiv.org/abs/2504.05299
- BCCD dataset: https://github.com/Shenggan/BCCD_Dataset
