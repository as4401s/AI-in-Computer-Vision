# AI in Computer Vision 24: SAM 3 and SAM 3.1 in Python: Interactive Concept and Video Segmentation

Code for the twenty-fourth video of the course. We build a tool: you type "forklift", you click a few times, and the mask follows through the film.

## What the video covers
Text prompts, plus and minus clicks (prompt refinement), where to click and how many clicks a thing needs, the memory that follows a thing through a film, a person who walks in front of it (occlusion recovery), a correction in the middle of the film, the finder and the follower inside SAM 3, points for real things and for mistakes, and sixteen things in one memory (multiplexing) in SAM 3.1.

## What is in this folder
| Path | What it does |
|---|---|
| `code/highlighter.ipynb` | **Start here.** The interactive notebook: type a word, click with your mouse, and let the mask follow. |
| `code/highlighter.py` | The tool as a script: the word "a forklift.", two clicks, and 23 seconds of film. |
| `code/worked_examples.py` | Every small number that the video calculates by hand. Needs only NumPy. |
| `code/clicker.py` | How many clicks does a thing need? The computer clicks, always on the largest mistake. |
| `code/finder_and_follower.py` | The rules of SAM 3 with two small networks: match, count points, throw mistakes away. |
| `code/walk_in_front.py` | Our test: a woman from a second film walks in front of the forklift and hides it completely. |
| `code/correct_later.py` | A bad start, and one more click three seconds later. |
| `code/many_things.py` | Seconds per picture for 1, 2, 4, 8 and 16 things. |
| `code/scan_clicks.py` | Clicks on five organs in a CT scan, and the liver in 3D. |
| `code/wait_for_the_box.py` | A packing machine: when does the box stand still, so that a robot may take it? |
| `code/sam3_blocks.py` | Counts the parameters of every part of SAM 3, without the weights. |
| `code/sam31_tool.py` | The same tool with the real SAM 3.1. Shown in the video, but not run by us. |
| `code/clips.py` | Fetches the four short film clips. |

## How to run
Use a laptop or desktop with Python 3.10 or newer, or a free online notebook such as Google Colab. Open a terminal in the folder `code`.

```
pip install -r ../../requirements.txt
python worked_examples.py
python highlighter.py
python finder_and_follower.py
python walk_in_front.py
python correct_later.py
python many_things.py
python clicker.py
python scan_clicks.py
python wait_for_the_box.py
python sam3_blocks.py
```

For the notebook, also install `ipympl` and `ipywidgets`, and open `highlighter.ipynb` in Jupyter.

- `worked_examples.py` works at once. The other scripts fetch SAM 2.1 tiny (156 MB) and Grounding DINO tiny (690 MB).
- `clicker.py` needs the photos of part 21: run its `panoptic_coco.py` once.
- `scan_clicks.py` needs the CT scan of part 22, subject `s1404` of the TotalSegmentator dataset (see the README there).
- Everything runs on a normal processor. A film is slow there: on two processor cores, one picture takes three to five seconds.

## SAM 3 and SAM 3.1
The weights of SAM 3 and SAM 3.1 are behind a form, and they have their own licence, the SAM License of Meta. They need a strong graphics card. Read the licence before you use them. So this folder builds the same tool with two small networks that anybody can run, and `sam31_tool.py` shows the calls for the real one, as in the example of Meta (read on 28 December 2026).

## Licence of the networks
The code in this folder is our own. SAM 2.1 and Grounding DINO have the Apache 2.0 licence. The weights are not stored in this repository.

## Expected output
Times are different on every computer.

### `worked_examples.py`
```
1. Is the word there at all? The score of SAM 3: presence x match
   forklift  presence 0.97 x match 0.92 = 0.89
   bicycle   presence 0.03 x match 0.70 = 0.02

2. Where would you click? The deeper mistake wins
   missing part: 25 pixels deep, extra part: 19 pixels deep -> a plus in the missing part
   missing part: 12 pixels deep, extra part: 40 pixels deep -> a minus in the extra part

3. How far to the edge? A small mistake of 5 x 7 squares
   [[0 1 1 1 1 1 0]
    [1 1 2 2 2 1 1]
    [1 2 2 3 2 2 1]
    [1 1 2 2 2 1 1]
    [0 1 1 1 1 1 0]]
   the highest number is 3 : click there

4. Which box belongs to which mask? The overlap (IoU)
   mask 1: [0.86 0.02 0.  ]   best box: 1 (0.86)
   mask 2: [0.03 0.79 0.  ]   best box: 2 (0.79)
   box 3 has no mask: a new thing, number 3

5. The bookkeeper: plus one with a partner, minus one without
   a real car    16 pictures, 13 with a partner: 13 - 3 = +10
   a wrong box   16 pictures,  5 with a partner: 5 - 11 = -6
   pause and try 16 pictures,  7 with a partner: 7 - 9 = -2

6. The waiting time: 15 pictures
   at 30 pictures per second: 15 / 30 = 0.5 seconds

7. The notes of one thing: 7 pictures, 72 x 72 places, 64 numbers
   7 x 72 x 72 x 64 = 2,322,432 numbers
   20 things, each with its own notes: 46,448,640

8. Buckets: 16 things share one pass
     1 things:   1 passes alone, 1 with buckets
    16 things:  16 passes alone, 1 with buckets
    20 things:  20 passes alone, 2 with buckets
    40 things:  40 passes alone, 3 with buckets
   100 things: 100 passes alone, 7 with buckets

9. What comes out of one bucket? 5 tokens for every place
   3 masks + 1 score + 1 'is it there?' = 5,  5 x 16 = 80 tokens

10. How much time is there for a live film?
   30 pictures per second: 1000 / 30 = 33 milliseconds for every picture
```

### `highlighter.py`
```
a forklift: [702, 250, 943, 544] score 0.88
the word      51,118 pixels
+ the post    50,271 pixels
+ the load    59,217 pixels
92 pictures, 4.5 s per picture
it drives for 10 seconds and stands for 13 seconds
```

### `clicker.py`
```
20 photos [0.482 0.812 0.897 0.903 0.898 0.911 0.916 0.918]
40 photos [0.53  0.776 0.874 0.892 0.893 0.899 0.912 0.914]
60 photos [0.517 0.784 0.861 0.887 0.893 0.901 0.911 0.915]
80 photos [0.511 0.777 0.854 0.882 0.888 0.897 0.906 0.91 ]
92 photos, 166 things, SAM 2.1 (tiny)
   1 click   mean IoU 0.51    27 % of the things above 0.85
   2 clicks  mean IoU 0.79    50 % of the things above 0.85
   3 clicks  mean IoU 0.85    73 % of the things above 0.85
   4 clicks  mean IoU 0.88    80 % of the things above 0.85
   5 clicks  mean IoU 0.88    79 % of the things above 0.85
   6 clicks  mean IoU 0.90    84 % of the things above 0.85
   7 clicks  mean IoU 0.91    84 % of the things above 0.85
   8 clicks  mean IoU 0.91    87 % of the things above 0.85
```

### `finder_and_follower.py`
```
 0.0 s   0 masks   2 boxes, 0 known, 2 new   points {1: 1, 2: 1}
 0.2 s   2 masks
 0.4 s   2 masks   2 boxes, 2 known, 0 new   points {1: 2, 2: 2}
 0.6 s   2 masks
 0.8 s   2 masks   2 boxes, 2 known, 0 new   points {1: 3, 2: 3}
 1.0 s   2 masks
 1.2 s   2 masks   2 boxes, 2 known, 0 new   points {1: 4, 2: 4}
 1.4 s   2 masks
 1.6 s   2 masks   2 boxes, 2 known, 0 new   points {1: 5, 2: 5}
 1.8 s   2 masks
 2.0 s   2 masks   2 boxes, 2 known, 0 new   points {1: 6, 2: 6}
 2.2 s   2 masks
 2.4 s   2 masks   1 boxes, 1 known, 0 new   points {1: 5, 2: 7}
 2.6 s   2 masks
   ...
 8.0 s   2 masks   1 boxes, 1 known, 0 new   points {1: -3, 2: 19, 3: 2, 4: -2}
 8.2 s   2 masks
 8.4 s   2 masks   1 boxes, 1 known, 0 new   points {1: -4, 2: 20, 3: 2, 4: -2}
 8.6 s   2 masks
 8.8 s   2 masks   1 boxes, 1 known, 0 new   points {1: -5, 2: 21, 3: 2, 4: -2}
points at the end: {1: -5, 2: 21, 3: 2, 4: -2}   thrown away: [4]
```

### `walk_in_front.py`
```
 0.0 s   score  19.5 there   82,303 pixels
 0.1 s   score   8.3 there   83,386 pixels
 0.2 s   score   8.3 there   84,082 pixels
 0.3 s   score   8.1 there   85,322 pixels
 0.4 s   score   8.3 there   86,211 pixels
 0.5 s   score   8.6 there   86,172 pixels
 0.6 s   score   8.4 there   86,635 pixels
 0.7 s   score   8.2 there   86,713 pixels
 0.8 s   score   8.2 there   87,129 pixels
 0.9 s   score   8.2 there   87,508 pixels
 1.0 s   score   8.2 there   87,807 pixels
 1.1 s   score   8.2 there   87,938 pixels
 1.2 s   score   8.0 there   88,146 pixels
 1.3 s   score   7.5 there   88,450 pixels
 1.4 s   score   7.2 there   75,651 pixels
 1.5 s   score   7.1 there   39,904 pixels
 1.6 s   score   3.9 there    3,330 pixels
 1.7 s   score  -6.9 hidden       0 pixels
 1.8 s   score  -6.7 hidden       0 pixels
 1.9 s   score  -6.7 hidden       0 pixels
 2.0 s   score  -6.9 hidden       0 pixels
 2.1 s   score  -7.0 hidden       0 pixels
 2.2 s   score  -6.6 hidden       0 pixels
 2.3 s   score  -4.1 hidden       0 pixels
 2.4 s   score  -6.5 hidden       0 pixels
 2.5 s   score   0.4 there      245 pixels
 2.6 s   score  -1.3 hidden       0 pixels
 2.7 s   score  -6.4 hidden       0 pixels
 2.8 s   score  -1.9 hidden       0 pixels
 2.9 s   score   1.6 there      249 pixels
 3.0 s   score   7.5 there   27,771 pixels
 3.1 s   score   8.1 there   65,993 pixels
 3.2 s   score   7.9 there   88,244 pixels
 3.3 s   score   7.8 there   88,491 pixels
 3.4 s   score   7.8 there   88,498 pixels
 3.5 s   score   8.0 there   88,567 pixels
 3.6 s   score   7.9 there   88,532 pixels
 3.7 s   score   8.1 there   88,505 pixels
 3.8 s   score   8.0 there   88,585 pixels
 3.9 s   score   8.0 there   88,406 pixels
 4.0 s   score   8.1 there   88,399 pixels
 4.1 s   score   8.3 there   88,380 pixels
 4.2 s   score   8.4 there   88,436 pixels
 4.3 s   score   8.4 there   88,572 pixels
 4.4 s   score   8.4 there   88,588 pixels
 4.5 s   score   8.4 there   88,596 pixels
 4.6 s   score   8.3 there   88,633 pixels
 4.7 s   score   8.3 there   88,562 pixels
 4.8 s   score   8.3 there   88,622 pixels
 4.9 s   score   8.3 there   88,667 pixels
```

### `correct_later.py`
```
 4.0 s   without the correction   1,528 pixels   with it   1,528
 5.0 s   without the correction   1,736 pixels   with it   1,736
 6.0 s   without the correction   1,711 pixels   with it   1,711
 7.0 s   without the correction   1,945 pixels   with it  60,508
 8.0 s   without the correction   1,696 pixels   with it  69,372
 9.0 s   without the correction   1,839 pixels   with it  73,670
10.0 s   without the correction   2,056 pixels   with it  82,977
```

### `many_things.py`
```
  1 things:  3.23 seconds per picture
  2 things:  5.10 seconds per picture
  4 things: 10.81 seconds per picture
  8 things: 15.24 seconds per picture
 16 things: 33.73 seconds per picture
the look at the picture: 1.29 s, and 1.99 s for every thing
so 16 things need 10.4 times as long as one
```

### `scan_clicks.py`
```
liver         slice 239: 0.44  0.95  0.55  0.95  0.93  0.96  0.96  0.96

   the liver in 27 slices, clicks in 1 slice(s): Dice in 3D 0.880, worst slice 0.00

   the liver in 27 slices, clicks in 2 slice(s): Dice in 3D 0.890, worst slice 0.00

   the liver in 27 slices, clicks in 3 slice(s): Dice in 3D 0.906, worst slice 0.00
spleen        slice 237: 0.98  0.98  0.98  0.98  0.98  0.98  0.98  0.98
kidney_left   slice 210: 0.90  0.91  0.94  0.93  0.94  0.94  0.95  0.95
kidney_right  slice 176: 0.97  0.66  0.93  0.96  0.96  0.97  0.97  0.97
stomach       slice 239: 0.93  0.82  0.96  0.97  0.97  0.97  0.97  0.97
```

### `wait_for_the_box.py`
```
boxes at 4.0 s: [[580, 143, 1247, 693]] [0.92]
 0.0 s   score  -3.4         0 pixels      nan pixels/s   no box
 0.2 s   score  -3.4         0 pixels      nan pixels/s   no box
 0.4 s   score  -3.0         0 pixels      nan pixels/s   no box
 0.6 s   score  -3.6         0 pixels      nan pixels/s   no box
 0.8 s   score  -3.6         0 pixels      nan pixels/s   no box
 1.0 s   score  -3.5         0 pixels      nan pixels/s   no box
 1.2 s   score  -3.2         0 pixels      nan pixels/s   no box
 1.4 s   score  -3.3         0 pixels      nan pixels/s   no box
 1.6 s   score  -1.0         0 pixels      nan pixels/s   no box
 1.8 s   score   5.8     9,370 pixels      nan pixels/s   wait
 2.0 s   score   6.5    19,966 pixels      171 pixels/s   wait
 2.2 s   score   7.2    36,797 pixels      288 pixels/s   wait
 2.4 s   score   7.3    66,822 pixels      304 pixels/s   wait
 2.6 s   score   8.0    98,967 pixels      274 pixels/s   wait
 2.8 s   score   8.0   135,905 pixels      275 pixels/s   wait
 3.0 s   score   8.5   171,883 pixels      376 pixels/s   wait
 3.2 s   score   8.9   211,828 pixels      438 pixels/s   wait
 3.4 s   score   9.0   260,633 pixels      583 pixels/s   wait
 3.6 s   score   9.1   273,675 pixels      266 pixels/s   wait
 3.8 s   score   9.2   288,317 pixels      175 pixels/s   wait
 4.0 s   score  21.2   288,647 pixels       28 pixels/s   wait
 4.2 s   score   9.8   289,888 pixels        3 pixels/s   take it
 4.4 s   score   9.7   289,939 pixels        0 pixels/s   take it
 4.6 s   score   9.7   289,993 pixels        0 pixels/s   take it
 4.8 s   score   9.5   290,055 pixels        0 pixels/s   take it
 5.0 s   score   9.6   290,137 pixels        0 pixels/s   take it
 5.2 s   score   9.3   290,174 pixels        0 pixels/s   take it
 5.4 s   score   9.1   289,924 pixels        1 pixels/s   take it
 5.6 s   score   9.0   289,987 pixels        0 pixels/s   take it
 5.8 s   score   9.2   305,696 pixels      206 pixels/s   wait
 6.0 s   score   8.8   264,090 pixels      276 pixels/s   wait
 6.2 s   score   8.2   214,407 pixels      272 pixels/s   wait
 6.4 s   score   7.2   165,489 pixels      254 pixels/s   wait
 6.6 s   score   7.5   126,500 pixels      195 pixels/s   wait
 6.8 s   score   6.7   102,142 pixels      125 pixels/s   wait
 7.0 s   score   5.9    78,609 pixels      120 pixels/s   wait
 7.2 s   score   5.0    78,481 pixels       14 pixels/s   wait
 7.4 s   score   4.8    76,703 pixels       21 pixels/s   wait
 7.6 s   score   4.1    80,627 pixels       22 pixels/s   wait
 7.8 s   score   3.9    79,746 pixels        5 pixels/s   wait
```

### `sam3_blocks.py`
```
the eye: image encoder                    454,038,784    52.8 %
the ear: text encoder                     353,462,272    41.1 %
example boxes: exemplar encoder             8,083,456     0.9 %
finder: fusion encoder                      9,472,512     1.1 %
finder: decoder with 200 questions         11,575,093     1.3 %
finder: masks                               2,298,881     0.3 %
finder: does it fit to the words?           1,182,976     0.1 %
follower: memory attention                  5,922,304     0.7 %
follower: mask decoder                      4,215,109     0.5 %
follower: memory encoder                    1,384,608     0.2 %
follower: its own view of the picture       7,802,112     0.9 %
all of SAM 3                              859,921,848
questions of the finder: 200
layers of the memory attention: 4
pictures in the memory bank: 7
a picture is 1008 pixels wide, in squares of 14
```

## Look twice
- The word is important. "a person." finds the man in the truck, but not the driver. "a wooden reel." marks the forklift.
- In the street film, the follower jumps from car number 1 to a wrong car after a long time behind a tree. The points of the finder are below zero at that moment, so the wrong mask is not shown.
- A correction in the middle of the film must become a note of its own. In `Highlighter.click`, one line takes care of that. Without it, the memory calculates the picture again and forgets your click.
- These networks learned from normal photos. A doctor checks every outline in a scan.
