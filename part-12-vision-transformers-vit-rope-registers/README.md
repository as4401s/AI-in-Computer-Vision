# AI in Computer Vision 12: Vision Transformers, From Patches to RoPE and Registers

Code for the twelfth video of the course. It cuts a photo into patches, builds attention and a whole Vision Transformer from zero, turns queries and keys with rotary positions, calculates attention in small tiles, and finds strange tokens inside of a trained network.

## What the video covers
Patch embedding as a strided convolution, query, key and value, multi-head attention, the transformer block, learned position embeddings and their problem with wide photos, 2D axial rotary position embedding (RoPE) and RoPE mixed, IO-aware tiling (FlashAttention), high-norm tokens, register tokens, and two examples: a self-driving car and tissue under the microscope.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand: patches, attention, softmax, RoPE, tiles, the length of a token. |
| `code/vit.py` | A whole Vision Transformer from zero. Every step prints its shape. With trained weights, it knows the corgi. |
| `code/puzzle.py` | The puzzle test: mix all patches, with and without positions. And a look at the learned positions. |
| `code/rope.py` | Rotary position embedding along two axes, in about twenty lines, and three tests of it. |
| `code/tiles.py` | Attention in small tiles, the idea of FlashAttention, against the whole table and against PyTorch. |
| `code/strange_tokens.py` | Looks for very long tokens in a network without and with register tokens. |
| `code/wide_photos.py` | Square and wide photos: one long list of positions, a stretched list, and RoPE. |
| `code/tissue.py` | Medical example: tissue under the microscope, with an honest test and a careless test. |
| `data/` | Three pictures for the scripts. Downloads and results land here too. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. No graphics card is needed. The first run downloads the trained networks (up to about 350 MB each) through the package timm. `wide_photos.py` downloads ImageNette in 320 pixels (about 330 MB), and `tissue.py` downloads 258 MB of photos and needs about half an hour without a graphics card. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/vit.py
python code/puzzle.py
python code/rope.py
python code/tiles.py
python code/strange_tokens.py
python code/wide_photos.py
python code/tissue.py
```

## Expected output
### `worked_examples.py`
```
224 / 16 = 14 patches in a row, 14 * 14 = 196 patches, with the class token 197
numbers in one patch: 16 * 16 * 3 = 768
patches of 8 x 8 pixels: 784 patches (4 times as many), 16 times as many pairs
320 x 320 pixels: 400 patches, with the class token 401
scores: [2. 2. 0.]   divided by the root of 2: [1.41 1.41 0.  ]   shares: ['45 %', '45 %', '11 %']
seat 1 and seat 3: turned by 30 and 90 degrees, score 0.50
seat 4 and seat 6: turned by 120 and 180 degrees, score 0.50
pause and try: 10 degrees for every seat, seat 2 and seat 11: 90 degrees, after 5 seats more: 90 degrees
224 x 224 pixels: 196 patches, a table with 38,416 numbers, 0.2 MB for one head (4 bytes for every number)
1792 x 1792 pixels: 12,544 patches, a table with 157,351,936 numbers, 629.4 MB for one head (4 bytes for every number)
tile [2, 1]: the sum so far is 3
tile [5]: the sum so far is 8
shares at the end: ['2/8', '1/8', '5/8'] = ['25.0 %', '12.5 %', '62.5 %']
length of (3, 4): root of 9 + 16 = root of 25 = 5
four registers: 4 * 768 = 3,072 weights, 0.0035 % of ViT-B/16
224 x 448 pixels: 14 rows, 28 columns, 392 patches
```

### `vit.py`
```
one patch is a list of 768 numbers;  patches: (1, 196, 768)
largest difference between by hand and convolution: 0.000002
  patches           590,592 weights
  one block       7,087,872 weights
  twelve blocks  85,054,464 weights
  last layer        769,000 weights
  all together   86,567,656 weights
  photo                        (1, 3, 224, 224)
  patches                      (1, 196, 768)
  with the class token         (1, 197, 768)
  after twelve blocks          (1, 197, 768)
  scores, class token only     (1, 1000)
  Pembroke               70.6 %
  Cardigan               16.0 %
  dingo                  0.6 %
```

### `puzzle.py`
```
with positions
  patches in order  Pembroke             70.6 %
  patches mixed     tile roof            51.8 %
  largest difference of the 1,000 scores: 8.614101
without positions
  patches in order  ocarina              10.9 %
  patches mixed     ocarina              10.9 %
  largest difference of the 1,000 scores: 0.000010
seat in row 7, column 7, compared with (cosine):
  the next seat 0.83   same row, far away 0.21   same column, far away 0.10   the corner -0.50
```

### `rope.py`
```
seat 1 and seat  3: turned by   30 and   90 degrees, score 0.50
seat 4 and seat  6: turned by  120 and  180 degrees, score 0.50
seat 2 and seat 11: turned by   20 and  110 degrees, score 0.00
224 x 224 pixels: 14 rows, 14 columns, angles (196, 32)
160 x 320 pixels: 10 rows, 20 columns, angles (200, 32)
224 x 448 pixels: 14 rows, 28 columns, angles (392, 32)
queries (196, 64) -> turned (196, 64)
picture moved by 5 rows and 3 columns, largest change of a score: 0.000015
length of a token before 8.370 and after the turn 8.370
```

### `tiles.py`
```
after the first tile : ['2/3', '1/3']
after the second tile: ['2/8', '1/8', '5/8']
224 x 224 pixels, 196 tokens, table with 38,416 numbers
  whole table     0.1 ms,    0.2 MB   tiles     0.2 ms, 0.15 MB   PyTorch     0.1 ms   largest difference 0.000001
896 x 896 pixels, 3,136 tokens, table with 9,834,496 numbers
  whole table    43.5 ms,   39.3 MB   tiles    33.3 ms, 0.26 MB   PyTorch    20.3 ms   largest difference 0.000000
1792 x 1792 pixels, 12,544 tokens, table with 157,351,936 numbers
  whole table   938.0 ms,  629.4 MB   tiles   633.2 ms, 0.26 MB   PyTorch   335.9 ms   largest difference 0.000000
```

### `strange_tokens.py`
```
without registers: 86,579,712 weights, 1 extra tokens
  corgi.jpg   longest token against a normal one, block 1 to 12: 1.7 1.6 1.4 1.4 1.4 1.5 1.6 2.6 48.5 31.0 19.2 1.2
              tokens that are more than five times as long after block 9: 4 of 1369
  street.jpg  longest token against a normal one, block 1 to 12: 2.5 1.8 1.5 1.4 1.4 1.9 1.7 2.4 48.5 31.8 19.6 3.0
              tokens that are more than five times as long after block 9: 4 of 1369
with four registers: 86,582,016 weights, 5 extra tokens
  corgi.jpg   longest token against a normal one, block 1 to 12: 1.7 1.5 1.5 1.4 1.5 1.4 1.5 1.5 1.3 1.4 1.4 1.2
              tokens that are more than five times as long after block 9: 0 of 1369
  street.jpg  longest token against a normal one, block 1 to 12: 2.3 1.8 1.6 1.5 1.4 1.4 1.5 1.5 1.3 1.5 1.6 1.4
              tokens that are more than five times as long after block 9: 0 of 1369
```

### `wide_photos.py`
```
1,000 photos with 224 x 224 pixels: 14 rows, 14 columns
  learned list, one long row   right for 84.9 %
  learned list, stretched      right for 84.9 %
  RoPE                         right for 86.2 %
1,000 photos with 160 x 320 pixels: 10 rows, 20 columns
  learned list, one long row   right for 48.3 %
  learned list, stretched      right for 80.8 %
  RoPE                         right for 82.0 %
```

### `tissue.py`
```
slide  1 is new: right for 83 % of 401 photos
slide  2 is new: right for 86 % of 284 photos
slide  3 is new: right for 80 % of 740 photos
slide  4 is new: right for 80 % of 381 photos
slide  5 is new: right for 86 % of 661 photos
slide  6 is new: right for 88 % of 1,061 photos
slide  7 is new: right for 79 % of 503 photos
slide  8 is new: right for 53 % of 389 photos
slide  9 is new: right for 70 % of 342 photos
slide 10 is new: right for 94 % of 238 photos
honest test, all ten slides: 80.9 % of 5,000 photos
  tumour                        90 %
  muscle and connective tissue  68 %
  mixed tissue                  70 %
  immune cells                  81 %
  dead cells and mucus          58 %
  healthy glands                96 %
  fat                           97 %
  empty                         88 %
careless test, photos of the same slides in both parts: 93.5 %
large picture: 49 x 49 places, tumour 55 %, healthy glands 29 %, immune cells 10 %, mixed tissue 4 %, dead cells and mucus 1 %, muscle and connective tissue 1 %, fat 0 %
saved data/tissue_colours.jpg
```

The times of `tiles.py` depend on your computer. What stays the same is that the whole table grows with the square of the number of tokens, and that the tiles don't.

Two results are different from what many people expect, and they are real. RoPE is only about one percent better than a stretched list in our test with wide photos. And in the smaller network that we use, the strange tokens always sit in the upper left corner. In the larger networks of the paper, they sit in boring places of the picture.

## The formulas of this video
| Formula | In words |
|---|---|
| `N = (H / P) * (W / P)` | how many patches of P x P pixels a photo has |
| `Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V` | compare every question with every badge, make shares, and mix the values |
| `new x = x cos a - y sin a`, `new y = x sin a + y cos a` | RoPE: turn a pair of numbers by the angle a |
| `a = p * theta` | the angle is the position times a speed |
| `norm = sqrt(sum of x_i ** 2)` | how long is a token? |

## The words of this video
| Word | Meaning |
|---|---|
| patch token | a small square of the photo, as a list of numbers |
| query, key, value | what am I looking for, what can I offer, what do I say |
| attention | every token listens to the tokens that fit its question |
| class token | an extra token without a patch that writes the summary |
| position embedding | the information where a token sits |
| RoPE | rotary position embedding: queries and keys are turned, and only the distance counts |
| IO-aware tiling | the large table is calculated in small pieces, and never written down |
| high-norm token | a token that is much longer than all the others |
| register token | an extra token without a patch, for notes |

## Read more
- A. Vaswani and others, "Attention Is All You Need", 2017
- A. Dosovitskiy and others, "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", 2020
- J. Su and others, "RoFormer: Enhanced Transformer with Rotary Position Embedding", 2021
- T. Dao and others, "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness", 2022
- T. Darcet, M. Oquab, J. Mairal and P. Bojanowski, "Vision Transformers Need Registers", 2023
- B. Heo, S. Park, D. Han and S. Yun, "Rotary Position Embedding for Vision Transformer", 2024

This is educational content on how technology works, not medical advice. `tissue.py` is an experiment for learning, not a medical product.
