# AI in Computer Vision 4: Video Types, Containers and Compression

Code for the fourth video of the course. It measures how small a real video becomes, finds the movement of a block like every video codec does, squeezes one clip with seven strengths, and shows what a detector still sees afterwards.

## What the video covers
What a video is (frames, frame rate, aspect ratio, 4:2:0, interlacing), the container and the codec, the three kinds of waste (inside one picture, between the pictures, in the way the numbers are written), motion vectors and the residual, I-, P- and B-frames and the group of pictures, quantisation, entropy coding, the loop filter, bitrate, PSNR and SSIM, the family of codecs, what compression does to an AI, how to read a video for a model, timestamps, a video as a tensor, 3D convolution, optical flow, streaming, medical video, and codecs that are neural networks.

## What is in this folder
| Path | What it does |
|---|---|
| `code/raw_size_and_frame_types.py` | Compares the raw size with the file, calculates the bitrate, and lists the I-, P- and B-frames. |
| `code/motion_search.py` | Finds the step of a block with two loops, copies all blocks, and measures the residual. |
| `code/seven_strengths.py` | Saves the same clip with seven strengths and measures bytes, PSNR and SSIM. |
| `code/detector_and_compression.py` | Gives a squeezed parking lot to a real detector and counts what it still finds. |
| `code/clip_tensor.py` | Takes sixteen frames with a stride of four, makes a tensor, and runs a filter through time. |
| `data/` | A dog, a pineapple on a belt, and a parking lot. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. Three of the scripts also need the free tool [FFmpeg](https://ffmpeg.org). Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/raw_size_and_frame_types.py
python code/motion_search.py
python code/seven_strengths.py
python code/clip_tensor.py
python code/detector_and_compression.py
```

Use your own video: `python code/raw_size_and_frame_types.py my_video.mp4` and `python code/seven_strengths.py my_video.mp4`.

## Expected output
### `raw_size_and_frame_types.py`
```
1280 x 720 pixels, 289 frames
raw : 399,513,600 bytes
file: 1,625,612 bytes, 246 times smaller
bitrate: 1.35 million bits per second
one pixel: 0.049 bits (12 bits before)

the first frames: I:140,669 B:1,837 P:7,560 B:1,718 B:3,366 B:1,731 P:10,685 B:1,701
I-frames:  10,   168,214 bytes on average, 58.4 % of the file
P-frames:  79,     9,814 bytes on average, 26.9 % of the file
B-frames: 200,     2,111 bytes on average, 14.7 % of the file
```

### `motion_search.py`
```
same place : 8402
best place : 120
best step  : (18, 0)
4 x 4 pixels: 423 at the same place, 4 at the best place
mean difference without motion vectors: 7.28
mean difference with motion vectors   : 0.65
clearly different pixels: 13.8 % before, 0.4 % after
```

### `seven_strengths.py`
```
crf      bytes   PSNR     SSIM
 18  4,213,519   49.1 dB  0.996
 23  2,884,513   45.6 dB  0.992
 28  1,745,849   41.1 dB  0.982
 34    877,566   36.8 dB  0.959
 40    432,007   33.2 dB  0.919
 46    208,632   30.0 dB  0.857
 51    106,824   27.5 dB  0.786
```

In the video, every file is 547 bytes smaller. This is only the header of the file. It can be a little different with every version of FFmpeg.

### `clip_tensor.py`
```
shape   : [16, 3, 112, 112]
numbers : 602,112
range   : 0.0 to 0.99
covers  : 2.14 seconds
changed : 5.1 % of the pixels
filters : [64, 3, 3, 7, 7]
layer   : 28,224 parameters
network : 33,371,472 parameters
out     : [64, 16, 56, 56]
```

### `detector_and_compression.py`
```
original        {'person': 52, 'bicycle': 14, 'car': 30}
    8 x smaller {'person': 44, 'bicycle': 14, 'car': 28}
   21 x smaller {'person': 44, 'bicycle': 12, 'car': 25}
   44 x smaller {'person': 31, 'bicycle': 0, 'car': 16}
   77 x smaller {'person': 0, 'bicycle': 0, 'car': 2}
```

The number behind each thing says in how many of the 162 tested frames the network finds it. The size of the files depends on the version of FFmpeg, so your numbers can differ a little. The story stays the same: the bicycle disappears first, then the person. Of the large car, two frames are left.

## The formulas of this video
| Formula | In words |
|---|---|
| `d = v / f` | the way between two frames: speed divided by the frame rate |
| `size = width x height x bytes per pixel x frames` | the raw size of a video |
| `P(x, y) = F(x + u, y + v)` | the prediction copies a block from the old frame, moved by (u, v) |
| `R = new frame - P` | the residual is what is still wrong |
| `q = round(amount / step)` | quantisation, the only place where something gets lost |
| `step = 2 ^ ((QP - 4) / 6)` | six more QP make the step twice as large |
| `bits = -log2(p)` | what happens often gets a short code |
| `bitrate = bytes x 8 / seconds` | how many bits one second needs |
| `PSNR = 10 x log10(255^2 / MSE)` | how close the squeezed picture is, in decibels |
| `seconds = frames x stride / frame rate` | how much time a clip covers |

## The words of this video
| Word | Meaning |
|---|---|
| container | the box: it holds the pictures, the sound and the subtitles (MP4, MKV, WebM) |
| codec | the language inside of the box: how the pictures are written down (H.264, H.265, VP9, AV1) |
| motion vector | the arrow that says where a block came from |
| residual | the small rest after copying |
| I-, P-, B-frame | a full picture; a copy from an older frame; a copy from both sides |
| group of pictures | everything from one I-frame to the next |
| CRF, QP | the dial for the quality: a large number means a small file |
| artefacts | the marks that strong compression leaves behind |
| timestamp | the time of a frame, stored in the container |
| stride | how many frames we go forward to take the next one |
