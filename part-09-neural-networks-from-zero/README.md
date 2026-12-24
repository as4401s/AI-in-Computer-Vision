# AI in Computer Vision 9: Neural Networks from Zero

Code for the ninth video of the course. It builds a neural network by hand with numpy, checks it against PyTorch, trains a real digit reader, and shows what a learning rate, a start, an optimiser and overfitting do to it.

## What the video covers
The neuron, weights and bias, the activation function ReLU, layers and the multilayer perceptron, counting parameters, softmax, the cross-entropy loss, gradient descent and the learning rate, backpropagation worked out on two weights, the training loop, batches and epochs, SGD and Adam, initialisation, training, validation and test sets, overfitting and generalisation, a first digit classifier, and two examples: a cell test and post codes in a warehouse.

## What is in this folder
| Path | What it does |
|---|---|
| `code/worked_examples.py` | Every small number that the video calculates by hand: the neuron, softmax, the loss, the downhill steps, and the two weights of the backpropagation example. |
| `code/two_layer_numpy.py` | A network with one hidden layer from scratch, only with numpy, on the 8 x 8 digits of scikit-learn. Forward, loss, backward and update are written by hand. |
| `code/two_layer_pytorch.py` | The same network, the same start and the same batches in PyTorch. The numbers agree with the numpy version. |
| `code/learning_rate.py` | The same training with a small, a good and a much too large learning rate. |
| `code/mnist_mlp.py` | The network 784, 128, 10 with 101,770 parameters on the 28 x 28 digits of MNIST. Training, validation and test. Saves the weights for `parcels.py`. |
| `code/one_neuron.py` | One single neuron learns to tell a zero from a one. Saves a picture of its 784 weights. |
| `code/start_and_optimiser.py` | Three starts (all zeros, too large, He) and two optimisers (SGD and Adam). |
| `code/overfitting.py` | The same network with only 200 digits: right on the known digits, much worse on the new ones. |
| `code/parcels.py` | Post codes on parcels: when should the machine ask a person? And what happens if the digit is not in the middle? |
| `code/cells.py` | A small network on 30 measured numbers per cell sample. It counts the two kinds of mistakes separately. |
| `code/load_mnist.py` | Loads MNIST through torchvision. The first run downloads about 10 MB. |
| `data/` | The downloaded data and the trained network land here. See `data/README.md`. |

## How to run
Use a laptop or desktop with Python 3.9 or newer, or a free online notebook such as Google Colab. No graphics card is needed. Open a terminal in this folder.

```
pip install -r ../requirements.txt
python code/worked_examples.py
python code/two_layer_numpy.py
python code/two_layer_pytorch.py
python code/learning_rate.py
python code/mnist_mlp.py
python code/one_neuron.py
python code/start_and_optimiser.py
python code/overfitting.py
python code/parcels.py
python code/cells.py
```

Run `mnist_mlp.py` before `parcels.py`, because `parcels.py` loads the trained network.

## Expected output
### `worked_examples.py`
```
neuron: [ 1. -1.  1.] + bias -0.5 = 0.5   after ReLU: 0.5
ReLU of -3, 0, 2: [0 0 2]
784 x 128 + 128 = 100,480   128 x 10 + 10 = 1,290   together 101,770
e to the power of the scores: [7.39 2.72 1.  ]  softmax: [0.67 0.24 0.09]
right answer gets 0.90: loss 0.11
right answer gets 0.50: loss 0.69
right answer gets 0.10: loss 2.30
right answer gets 0.01: loss 4.61
learning rate 0.1: w goes [0.0, 0.6, 1.08, 1.46, 1.77]
learning rate 1.1: w goes [0.0, 6.6, -1.32, 8.18, -3.22]
forward: h = 2.0, prediction = 3.0, loss = 4.0
backward: d loss / d prediction = 4.0, for w2 8.0, for h 6.0, for w1 12.0
new weights: w1 = 0.40, w2 = 1.10   new prediction 0.88, new loss 0.01
check by trying it out: 12.01 for w1
50,000 pictures in batches of 64: 782 steps in one epoch
slope 10.0: SGD step 0.01000, Adam step 0.00100
slope 0.01: SGD step 0.00001, Adam step 0.00100
0.98 to the power of 5 = 0.90
```

### `two_layer_numpy.py`
```
weights: 2410
one number of the gradient: 0.000951  by trying it out: 0.000951
start      loss 2.319  right for new digits 15.3 %
epoch  1   loss 0.407  right for new digits 81.7 %
epoch  2   loss 0.223  right for new digits 84.7 %
epoch  5   loss 0.085  right for new digits 88.6 %
epoch 10   loss 0.064  right for new digits 90.3 %
epoch 30   loss 0.008  right for new digits 90.8 %
```

### `two_layer_pytorch.py`
```
weights: 2410
epoch  1   loss 0.407  right for new digits 81.7 %
epoch  2   loss 0.223  right for new digits 84.7 %
epoch  5   loss 0.085  right for new digits 88.6 %
epoch 10   loss 0.064  right for new digits 90.3 %
epoch 30   loss 0.008  right for new digits 90.8 %
```

### `learning_rate.py`
```
learning rate 0.001: loss 2.32 -> after 1 epoch 2.30 -> after 20 epochs 2.08   right 36 %
learning rate 0.5: loss 2.32 -> after 1 epoch 0.41 -> after 20 epochs 0.02   right 91 %
learning rate 5.0: loss 2.32 -> after 1 epoch 2.34 -> after 20 epochs 2.32   right 10 %
```

### `mnist_mlp.py`
```
one batch: (64, 784)
Linear  -> (64, 128)  weights 100,480
ReLU    -> (64, 128)  weights 0
Linear  -> (64, 10)  weights 1,290
all weights: 101,770
before the training: right for 10.4 % of the pictures
epoch  1  loss 0.378  validation: right for 94.1 %
epoch  2  loss 0.180  validation: right for 95.7 %
epoch  3  loss 0.129  validation: right for 96.5 %
epoch  4  loss 0.098  validation: right for 97.1 %
epoch  5  loss 0.077  validation: right for 97.3 %
epoch  6  loss 0.063  validation: right for 97.4 %
epoch  7  loss 0.052  validation: right for 97.5 %
epoch  8  loss 0.042  validation: right for 97.5 %
epoch  9  loss 0.035  validation: right for 97.5 %
epoch 10  loss 0.029  validation: right for 97.7 %
final test: right for 97.74 % of 10,000 pictures
saved data/mnist_mlp.pt
```

### `one_neuron.py`
```
training pictures: 12665  new pictures: 2115
step   0  loss 0.693  right for new digits 46.3 %
step   1  loss 0.128  right for new digits 99.6 %
step  10  loss 0.029  right for new digits 99.9 %
step 100  loss 0.009  right for new digits 99.9 %
saved data/weights_zero_one.png
```

### `start_and_optimiser.py`
```
start zeros    : first loss     2.30, after one epoch right for 10.6 %
start too large: first loss  6434.16, after one epoch right for 9.9 %
start He       : first loss     2.31, after one epoch right for 91.0 %
SGD : loss after 100 steps 1.48, after one epoch right for 88.5 %
Adam: loss after 100 steps 0.33, after one epoch right for 96.3 %
```

### `overfitting.py`
```
200 pictures, epoch   1: training loss 2.057, validation loss 2.129,  right 69 % and 51.7 %
200 pictures, epoch  10: training loss 0.594, validation loss 1.025,  right 91 % and 71.3 %
200 pictures, epoch  29: training loss 0.099, validation loss 0.716,  right 100 % and 77.8 %
200 pictures, epoch 200: training loss 0.002, validation loss 0.925,  right 100 % and 78.1 %
the validation loss is best after epoch 29
50,000 pictures, epoch 5: training loss 0.057, validation loss 0.089,  right 98.3 % and 97.3 %
```

### `parcels.py`
```
one digit: right for 97.7 %   five digits in a row: 89.0 %
every digit at least 50 % sure: 97 % of the parcels go alone, and 90.5 % of them are right
every digit at least 90 % sure: 77 % of the parcels go alone, and 97.5 % of them are right
every digit at least 99 % sure: 46 % of the parcels go alone, and 99.8 % of them are right
moved by 0 pixels: right for 97.7 %
moved by 1 pixels: right for 95.7 %
moved by 2 pixels: right for 84.0 %
moved by 3 pixels: right for 60.5 %
moved by 4 pixels: right for 36.5 %
moved by 6 pixels: right for 12.7 %
```

### `cells.py`
```
samples: 341 114 114  weights: 530
best epoch on the validation part: 65
limit 0.5: right 96.5 %,  cancers found 43 of 47,  false alarms 0
limit 0.1: right 96.5 %,  cancers found 44 of 47,  false alarms 1
```

Other versions of PyTorch or numpy can give slightly different numbers in the last digits. The method stays the same.

## The formulas of this video
| Formula | In words |
|---|---|
| `z = w1 x1 + w2 x2 + ... + b` | a neuron multiplies every input with a weight, adds everything up, and adds the bias |
| `ReLU(z) = max(0, z)` | negative numbers become zero, positive numbers stay |
| `784 x 128 + 128 + 128 x 10 + 10 = 101,770` | the parameters of the network |
| `p_i = e^(s_i) / sum(e^(s_j))` | softmax turns scores into parts that add up to one |
| `L = -log(p)` | the cross-entropy loss: small if the network gave the right answer a large part |
| `w_new = w - learning_rate * slope` | gradient descent: one step downhill |
| `dL/dw1 = dL/dp * dp/dh * dh/dw1` | the chain rule: multiply the slopes on the way back |

## The words of this video
| Word | Meaning |
|---|---|
| neuron | a small calculation: weights times inputs, plus a bias, then an activation function |
| weight | a number that says how important an input is |
| loss | one number that says how wrong the network is |
| gradient | the list of all slopes, one for every weight |
| learning rate | how large every step downhill is |
| backpropagation | the way to get all slopes in one walk from the end to the start |
| overfitting | learning the training examples by heart, and failing with new ones |

## Read more
- D. E. Rumelhart, G. E. Hinton and R. J. Williams, "Learning representations by back-propagating errors", Nature, 1986
- D. P. Kingma and J. Ba, "Adam: A Method for Stochastic Optimization", ICLR 2015
