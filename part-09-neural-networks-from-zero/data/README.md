# Data

Nothing large is stored here. The scripts load the data themselves.

| Data | Where it comes from | Licence |
|---|---|---|
| Handwritten digits, 8 x 8 pixels | inside scikit-learn (`load_digits`), from the UCI Machine Learning Repository | scikit-learn: BSD 3-Clause; UCI data set: CC BY 4.0 |
| MNIST, 28 x 28 pixels | downloaded by `code/load_mnist.py` through torchvision, by Yann LeCun, Corinna Cortes and Christopher J. C. Burges | CC BY-SA 3.0 |
| Breast Cancer Wisconsin (Diagnostic), 30 numbers per sample | inside scikit-learn (`load_breast_cancer`), from the UCI Machine Learning Repository, by William Wolberg, Olvi Mangasarian, Nick Street and W. Street | CC BY 4.0 |

`mnist_mlp.py` saves `mnist_mlp.pt` and `mnist_mlp.npz`, and `one_neuron.py` saves `weights_zero_one.png`. They are made on your computer and are not part of the repository.

The pictures in the video that show MNIST digits are shared under the same licence as MNIST, CC BY-SA 3.0. This is educational content on how technology works, not medical advice.
