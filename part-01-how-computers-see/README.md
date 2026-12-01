# AI in Computer Vision 1: How Computers See

Code for the first video of the course. It reproduces every number worked by hand in the video and prints the shapes and parameter counts of the models shown on screen.

## What the video covers
A picture is a grid of numbers (pixel, channel, tensor shape). A model turns those numbers into scores, and scores become labels, boxes and masks. The video builds two real architectures block by block, a small convolutional network and the Vision Transformer, then shows how one backbone feeds many heads, two ways a model goes wrong (shortcuts and data shift), and where the same ideas appear in hospitals, warehouses, cars, robots and drones.

## What is in this folder
| Path | What it holds |
|---|---|
| `code/worked_examples.py` | Every number worked by hand in the video: picture size, one convolution, softmax, the decision rule, IoU. Needs only NumPy. |
| `code/tiny_cnn_shapes.py` | The shape after every block and the parameter count of the small CNN and of ViT-B/16. Plain Python, with an optional check against real PyTorch models. |
| `code/pixels_to_decision.py` | Follow your own picture from pixels to a tensor, and optionally through a small pretrained model (ResNet-18) to a top-5 list of labels. |
| `data/cat.jpg` | Sample photo (300 x 451 pixels), CC0, by Stefan van der Walt, from the scikit-image sample data. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/tiny_cnn_shapes.py
python code/pixels_to_decision.py                      # sample photo
python code/pixels_to_decision.py my_picture.jpg       # your own picture
python code/pixels_to_decision.py my_picture.jpg --no-model   # numbers only
```

Change one number at a time (a pixel value, a weight, a box corner) and run again to see what happens.

## Expected output

### `worked_examples.py`
```
1. How many numbers does a picture hold?
   colour picture, 10 x 5 pixels, 3 channels: 150 numbers
   phone photo, 4,000 x 3,000 pixels, 3 channels: 36,000,000 numbers

2. One convolution: a 3 x 3 filter over a 5 x 5 patch
   patch (rows):
      0 0 0 9 9
      0 0 0 9 9
      0 0 0 9 9
      0 0 0 9 9
      0 0 0 9 9
   filter (rows): [-1 0 1] repeated 3 times
   output grid (3 x 3):
       0 27 27
       0 27 27
       0 27 27
   Each output row reads [0, 27, 27]: zero where the window is flat,
   large where the window sits on the edge.

3. From pixels to scores to percentages
   score for cat   :  1.90
   score for car   :  1.00
   score for parcel: -0.10
   cat   :   65 percent
   car   :   26 percent
   parcel:    9 percent
   top-1 answer: cat
   scores 2.0, 1.0, 0.1 give 66 percent, 24 percent, 10 percent
   decision rule 'act above 80': top = 65 percent -> ask a person for a quick look

4. Box overlap (IoU)
   box A area = 24, box B area = 24
   overlap = 16, union = 24 + 24 - 16 = 32
   IoU = 16 / 32 = 0.5
```

### `tiny_cnn_shapes.py`
```
Small CNN, input 3 x 32 x 32
layer                   output shape      parameters
conv1 (16 filters)      16 x 32 x 32             448
pool1                   16 x 16 x 16               0
conv2 (32 filters)      32 x 16 x 16           4,640
pool2                   32 x 8 x 8                 0
flatten                 2048                       0
final layer             10                    20,490
total parameters: 25,578

Vision Transformer ViT-B/16, input 3 x 224 x 224
layer                   output shape      parameters
patch layer             196 x 768            590,592
class token + position  197 x 768            152,064
12 blocks               197 x 768         85,054,464
final normalisation     197 x 768              1,536
output layer            1000                 769,000
total parameters: 86,567,656


Inside one ViT block:
  two layer norms                      3,072
  attention: query, key, value     1,771,776
  attention: output                  590,592
  MLP: expand                      2,362,368
  MLP: shrink                      2,360,064
  one block                        7,087,872

PyTorch check, small CNN : shapes 16x32x32, 16x16x16, 32x16x16, 32x8x8, 2048, 10
PyTorch check, small CNN : 25,578 parameters -> matches
PyTorch check, ViT-B/16  : 86,567,656 parameters -> matches
```
The last three lines appear only when PyTorch and torchvision are installed; otherwise the script prints that the check was skipped.

### `pixels_to_decision.py --no-model`
```
Step 1: the picture is a grid of numbers
  size: 451 x 300 pixels, 3 channels (red, green, blue)
  data type: uint8, smallest value 0, largest value 218
  numbers in the picture: 300 x 451 x 3 = 405,900
  red channel, top-left 3 x 3 corner:
     144 142 141
     146 144 143
     149 147 145

Step 2: the picture becomes a tensor
  shape (channels, height, width): (3, 224, 224)
  after scaling and normalising: smallest -2.12, largest 1.51, mean 0.01
```
With the model step on, the script also prints the shape after every ResNet-18 stage and the top five labels with their percentages. The first run downloads about 45 MB of learned parameters; the labels and percentages depend on your picture.

## The models, block by block

### Small convolutional network (25,578 parameters)
```
picture 3 x 32 x 32
 -> conv 3x3, 16 filters      16 x 32 x 32     3x3x3x16 + 16        =    448
 -> max pool 2x2              16 x 16 x 16     no parameters
 -> conv 3x3, 32 filters      32 x 16 x 16     3x3x16x32 + 32       =  4,640
 -> max pool 2x2              32 x 8 x 8       no parameters
 -> flatten                   2048             32 x 8 x 8 = 2048
 -> final layer               10 scores        2048x10 + 10         = 20,490
                                               448 + 4,640 + 20,490 = 25,578
```
Each filter slides over the picture and answers one question, such as "is there an edge here?". The first block finds simple patterns, the second combines them into larger ones, and the final layer turns the 2,048 numbers into one score per class. The model learns its parameters from labelled examples.

### Vision Transformer ViT-B/16 (86,567,656 parameters)
```
picture 3 x 224 x 224
 -> cut into 16x16 patches    14 x 14 = 196 patches, each a list of 768 numbers
                              (a 16x16 convolution with step 16: 16x16x3x768 + 768 = 590,592)
 -> add a class token and a position for every token       197 x 768   (768 + 197x768 = 152,064)
 -> 12 identical blocks       197 x 768        each block 7,087,872:
        two layer norms                        2 x 1,536                    =     3,072
        attention: query, key, value           768x2304 + 2304              = 1,771,776
        attention: output                      768x768 + 768                =   590,592
        MLP expand                             768x3072 + 3072              = 2,362,368
        MLP shrink                             3072x768 + 768               = 2,360,064
                                               12 blocks x 7,087,872        = 85,054,464
 -> final normalisation       197 x 768        2 x 768                      =     1,536
 -> output layer              1000 scores      768x1000 + 1000              =   769,000
                                               total                        = 86,567,656
```
Attention lets every patch look at every other patch and decide which ones matter for the answer. The class token collects the result, and the output layer turns it into 1,000 scores.

### ResNet-18 (11,689,512 parameters), used in `pixels_to_decision.py`
```
picture 3 x 224 x 224
 -> convolution 7x7, 64 filters, step 2      64 x 112 x 112
 -> pooling 3x3, step 2                      64 x 56 x 56
 -> stage 1: two residual blocks             64 x 56 x 56
 -> stage 2: two residual blocks             128 x 28 x 28
 -> stage 3: two residual blocks             256 x 14 x 14
 -> stage 4: two residual blocks             512 x 7 x 7
 -> average over the 7 x 7 grid              512 x 1 x 1
 -> final layer                              1000 scores
```
A residual block adds its input back to its output. That shortcut gives learning a direct path through the network and makes deep networks easier to train.

## Notes
- The three code files were run with Python 3.13, NumPy 2.5.3, Pillow 13.0.0, PyTorch 2.15.0 and torchvision 0.29.2. The pretrained download in `pixels_to_decision.py` needs internet access the first time.
- Sample data licence: `data/cat.jpg` is CC0 (no copyright restrictions).
