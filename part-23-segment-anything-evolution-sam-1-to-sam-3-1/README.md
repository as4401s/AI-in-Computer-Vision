# AI in Computer Vision 23: Segment Anything Evolution: SAM 1 to SAM 2, SAM 3 and SAM 3.1

Code for the twenty-third video of the course. We point at a thing, and a network cuts it out. Then we follow a car through a film, with a memory and without one. And at the end, we only say "package", and all packages get their outline.

## What the video covers
Promptable segmentation, the image encoder, the prompt encoder and the mask decoder of SAM, one click with three answers, the winner-takes-all loss, clicks on every place, the memory bank and the memory attention of SAM 2, the question "is it there at all?", concept segmentation with SAM 3 (finder, follower, presence score), and the object multiplexing of SAM 3.1.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand. Needs only NumPy. |
| `code/one_click.py` | SAM 1 on one photo: one click, three answers, a second click, a box, and a click on every place. |
| `code/one_click_test.py` | How good is one click? A test with the photos of COCO. |
| `code/winner_takes_all.py` | A tiny network learns with one answer and with three answers. |
| `code/video_memory.py` | SAM 2 follows a car, with its memory and without it. |
| `code/memory_look.py` | Where does the memory attention look? |
| `code/is_it_there.py` | One second of a different film in the middle: does SAM 2 see that the car is gone? |
| `code/words_to_masks.py` | The idea of SAM 3 with two small networks: a word goes in, all things get a mask and a number. |
| `code/count_on_belt.py` | Counts the packages that lie on the belt, from the masks of `words_to_masks.py`. |
| `code/scan_as_film.py` | One click on a kidney, and SAM 2 follows it through a CT scan. |
| `code/clips.py` | Fetches the two short film clips. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/winner_takes_all.py
python code/one_click.py
python code/video_memory.py
python code/memory_look.py
python code/is_it_there.py
python code/words_to_masks.py
python code/count_on_belt.py
python code/one_click_test.py
python code/scan_as_film.py
```

- `worked_examples.py` and `winner_takes_all.py` work at once.
- `one_click.py` fetches SAM 1 with the small encoder (375 MB). The film scripts fetch SAM 2.1 tiny (156 MB), and `words_to_masks.py` also Grounding DINO tiny (690 MB).
- Run `video_memory.py` before `memory_look.py`, and `words_to_masks.py` before `count_on_belt.py`.
- `one_click_test.py` needs the photos of part 21: run its `panoptic_coco.py` once.
- `scan_as_film.py` needs the CT scan of part 22, subject `s1404` of the TotalSegmentator dataset (see the README there).
- Everything runs on a normal processor. A film is slow there: on two processor cores, SAM 2 needs about five seconds for every picture.

## SAM 3 and SAM 3.1
SAM 3 has about 850 million parameters and needs a large graphics card. Its weights are behind a form, and they have their own licence, the SAM License of Meta. Read it before you use them. So this folder shows the idea with two small networks that anybody can run.

## Licence of the networks
The code in this folder is our own. SAM 1, SAM 2.1 and Grounding DINO have the Apache 2.0 licence. The weights are not stored in this repository.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
1. The image encoder: how many places, and how many numbers?
   1024 / 16 = 64     64 x 64 = 4,096 places, 256 numbers each: 1,048,576
2. Does this place belong to the thing? Compare two short lists
   on the thing  1 x  3 + 2 x 1 =  5     certainty 0.99
   next to it    1 x -2 + 2 x 0 = -2     certainty 0.12
3. Slow once, then fast: 6.8 seconds for the photo, 0.07 seconds for a click, ten clicks
   everything again for every click: 10 x (6.8 + 0.07) = 68.7 s     SAM: 6.8 + 10 x 0.07 = 7.5 s
4. Winner takes all: three answers, one truth, and the loss of every answer
   losses [0.5  0.35 0.08]: the smallest one is 0.08, so only answer 3 learns
   the mean of all three would be 0.31, and all three would learn the same thing
5. Pause and try: 7 seconds for the photo, 0.1 seconds for a click, twenty clicks
   7 + 20 x 0.1 = 9 seconds
6. A click on every place: 32 x 32 clicks, three answers each
   32 x 32 = 1,024 clicks     x 3 = 3,072 answers
7. Memory attention: one place of the new picture asks three notes
   scores [2, 1, 0] -> shares [0.67 0.24 0.09]
   notes [10 20 60]: 0.67 x 10 + 0.24 x 20 + 0.09 x 60 = 16.9
8. Is it there at all? The occlusion score
   score  4: certainty 0.98, draw the mask
   score -3: certainty 0.05, the thing is hidden, no mask
9. The presence score: first, is there a forklift at all? Then, is it this box?
   there is one: 0.95 x this box: 0.90 = 0.855
   there is one: 0.05 x this box: 0.90 = 0.045
10. Multiplexing: up to 16 things in one pass
   40 things: alone 40 passes, together 40 / 16 = 2.50, so 3 passes
   50 things: alone 50 passes, together 50 / 16 = 3.12, so 4 passes
```

### `one_click.py`
```
{'shared_image_embedding': '256', 'vision_encoder': '89,670,912', 'prompt_encoder': '6,476', 'mask_decoder': '4,058,340'}
looking at the picture, once: 5.91 s, [1, 256, 64, 64]
one click: 73 ms
   whole      score 0.86   29,816 pixels
   part       score 0.81   12,180 pixels
   small part score 0.92    5,677 pixels
belt       1 click(s): score 0.73    71,288 pixels
belt_plus  2 click(s): score 0.96   150,631 pixels
belt_minus 2 click(s): score 0.93   131,903 pixels
belt_large 1 click(s): score 0.93   357,246 pixels
a box: score 0.97   28,889 pixels
everything: 1024 clicks, 3072 answers, 843 good ones, 100 different things, 129 s
```

### `one_click_test.py`
```
20 photos [0.343 0.435 0.788 0.83 ]
40 photos [0.381 0.448 0.747 0.783]
60 photos [0.39  0.461 0.76  0.782]
80 photos [0.401 0.457 0.758 0.78 ]
92 photos, 166 things
   one click, one answer                      mean IoU 0.41
   one click, the answer with the best score  mean IoU 0.46
   one click, the best of the three answers   mean IoU 0.77
   a box                                      mean IoU 0.79
```

### `winner_takes_all.py`
```
1 answer(s): overlap with the label 0.17, the parcel 1.00, the row 0.33, mean 0.50
3 answer(s): overlap with the label 1.00, the parcel 1.00, the row 1.00, mean 1.00
```

### `video_memory.py`
```
 0.0 s   score   20.4 there    memory  63,603 pixels   no memory  63,603 pixels
 0.5 s   score    8.4 there    memory  58,158 pixels   no memory     555 pixels
 1.0 s   score    8.1 there    memory  50,262 pixels   no memory   1,227 pixels
 1.5 s   score    8.2 there    memory  44,053 pixels   no memory     385 pixels
 2.0 s   score    8.4 there    memory  38,275 pixels   no memory     340 pixels
 2.5 s   score    8.3 there    memory  33,943 pixels   no memory     343 pixels
 3.0 s   score    7.4 there    memory  30,186 pixels   no memory     750 pixels
 3.5 s   score    7.2 there    memory  26,880 pixels   no memory     711 pixels
 4.0 s   score    7.2 there    memory  15,790 pixels   no memory     680 pixels
 4.5 s   score    3.6 there    memory   1,308 pixels   no memory  83,611 pixels
 5.0 s   score    6.2 there    memory   9,613 pixels   no memory  16,244 pixels
 5.5 s   score    6.6 there    memory  15,162 pixels   no memory  13,806 pixels
 6.0 s   score    6.7 there    memory  15,869 pixels   no memory  11,492 pixels
 6.5 s   score    6.9 there    memory  13,278 pixels   no memory   8,921 pixels
 7.0 s   score    6.8 there    memory  10,654 pixels   no memory   7,640 pixels
 7.5 s   score    6.9 there    memory   8,135 pixels   no memory   6,111 pixels
```

### `memory_look.py`
```
   note the click   24.9 %
   note 5.0 s        7.7 %
   note 5.1 s        5.6 %
   note 5.2 s        6.3 %
   note 5.3 s        8.0 %
   note 5.4 s       10.6 %
   note 5.5 s       29.7 %
   short lists       7.2 %
```

### `is_it_there.py`
```
picture  0 street    score   20.4   63,603 pixels
picture  1 street    score    8.4   63,589 pixels
picture  2 street    score    8.3   59,902 pixels
picture  3 street    score    8.2   56,380 pixels
picture  4 street    score    8.2   53,183 pixels
picture  5 street    score    8.0   50,253 pixels
picture  6 street    score    8.2   47,716 pixels
picture  7 street    score    8.2   45,095 pixels
picture  8 street    score    8.2   42,581 pixels
picture  9 street    score    8.1   40,595 pixels
picture 10 parcels   score   -2.1        0 pixels
picture 11 parcels   score   -4.5        0 pixels
picture 12 parcels   score   -4.2        0 pixels
picture 13 parcels   score   -4.4        0 pixels
picture 14 parcels   score   -4.2        0 pixels
picture 15 parcels   score   -4.2        0 pixels
picture 16 street    score    6.7   38,119 pixels
picture 17 street    score    6.8   36,152 pixels
picture 18 street    score    7.0   34,230 pixels
picture 19 street    score    7.1   33,182 pixels
picture 20 street    score    7.2   31,687 pixels
picture 21 street    score    6.5   30,090 pixels
picture 22 street    score    6.4   28,717 pixels
picture 23 street    score    6.4   27,361 pixels
```

### `words_to_masks.py`
```
a cardboard box.   1 things in the first picture
a package.         5 things in the first picture
picture   0: 5 parcels, 5 so far
picture   1: 5 parcels, 5 so far
picture   2: 5 parcels, 5 so far
picture   3: 5 parcels, 5 so far
picture   4: 5 parcels, 5 so far
picture   5: 6 parcels, 6 so far
   ...
picture  35: 9 parcels, 9 so far
picture  36: 8 parcels, 9 so far
picture  37: 8 parcels, 9 so far
picture  38: 8 parcels, 9 so far
picture  39: 8 parcels, 9 so far
40 pictures, 9 parcels, 1194 s
```

### `count_on_belt.py`
```
   package 1: in 40 pictures,  75 % of its lower edge
   package 2: in 40 pictures,  58 % of its lower edge
   package 3: in 40 pictures,  88 % of its lower edge
   package 4: in 23 pictures,  52 % of its lower edge
   package 5: in 40 pictures,  88 % of its lower edge
   package 6: in 35 pictures,  24 % of its lower edge   -> not on the belt
   package 7: in 30 pictures,  57 % of its lower edge
   package 8: in 15 pictures,  93 % of its lower edge
   package 9: in  5 pictures,  97 % of its lower edge
9 packages in the film, 8 of them on the belt
```

### `scan_as_film.py`
```
kidney_left   slice 210: one click, three answers: 0.06 (0.81)  0.81 (0.85)  0.92 (0.91)   box 0.89
kidney_left   one click, 45 slices: Dice in 3D 0.927
kidney_right  slice 176: one click, three answers: 0.08 (0.69)  0.96 (0.97)  0.61 (0.82)   box 0.95
kidney_right  one click, 42 slices: Dice in 3D 0.912
spleen        slice 237: one click, three answers: 0.09 (0.82)  0.36 (0.76)  0.94 (0.96)   box 0.90
liver         slice 239: one click, three answers: 0.43 (0.94)  0.58 (0.80)  0.84 (0.85)   box 0.82
```

## Look twice
- The three answers of SAM have no names. SAM knows where a thing ends, but not what it is.
- The three answers of the tiny network need a common start. Change 100 to 0 in `winner_takes_all.py`, and one answer wins every time.
- The word is important. With "a parcel. a cardboard box." our finder overlooks the black packages. With "a package." it finds all of them on the belt.
- These networks learned from normal photos. On the kidneys, the best score picks the best answer. On the liver, it picks the wrong one (Dice 0.43). So a doctor checks every outline.
