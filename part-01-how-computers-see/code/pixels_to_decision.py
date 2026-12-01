"""
pixels_to_decision.py - follow your own picture from pixels to scores to a label.

What it does
    1. Opens a picture (the sample cat photo, or any picture you give it) and shows that it is a grid of numbers:
       its size, channels, value range, and the numbers in one small corner.
    2. Turns it into the tensor a model expects: 3 channels x 224 x 224, scaled and normalised.
    3. Optional: if PyTorch and torchvision are installed, runs a small pretrained classifier
       (ResNet-18), prints the shape after every stage, and lists the top 5 labels as percentages.
       This part downloads about 45 MB of learned parameters the first time you run it.

What it needs
    Python 3.9 or newer, NumPy and Pillow:        pip install numpy pillow
    For the optional model step:                  pip install torch torchvision
    Works on a laptop or desktop CPU, and in a free online notebook such as Google Colab.

How to run
    python pixels_to_decision.py                       (uses ../data/cat.jpg)
    python pixels_to_decision.py my_picture.jpg        (your own picture)
    python pixels_to_decision.py my_picture.jpg --no-model   (numbers only, no model)

ResNet-18 in plain words (the architecture used in step 3)
    picture 3 x 224 x 224
    -> first convolution (7 x 7, 64 filters, step 2)          : 64 x 112 x 112
    -> pooling (3 x 3, step 2)                                : 64 x 56 x 56
    -> stage 1: two residual blocks, 64 channels              : 64 x 56 x 56
    -> stage 2: two residual blocks, 128 channels             : 128 x 28 x 28
    -> stage 3: two residual blocks, 256 channels             : 256 x 14 x 14
    -> stage 4: two residual blocks, 512 channels             : 512 x 7 x 7
    -> average over the 7 x 7 grid                            : 512 x 1 x 1 (512 numbers)
    -> final layer, one score per ImageNet class              : 1,000 scores
    A residual block adds its input back to its output, which makes deep networks easier to train.
    Total: 11,689,512 learned parameters.
"""

import argparse
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PICTURE = os.path.join(HERE, "..", "data", "cat.jpg")

# The statistics ImageNet-trained models expect (one mean and one spread per colour channel).
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def show_the_numbers(picture):
    """Print what the picture really is: a grid of numbers with a shape."""
    pixels = np.asarray(picture)  # shape: height x width x channels
    height, width, channels = pixels.shape
    print("Step 1: the picture is a grid of numbers")
    print(f"  size: {width} x {height} pixels, {channels} channels (red, green, blue)")
    print(f"  data type: {pixels.dtype}, smallest value {pixels.min()}, largest value {pixels.max()}")
    print(f"  numbers in the picture: {height} x {width} x {channels} = {pixels.size:,}")
    # Look at the top-left 3 x 3 corner of the red channel.
    print("  red channel, top-left 3 x 3 corner:")
    for row in pixels[:3, :3, 0]:
        print("    ", " ".join(f"{int(v):3d}" for v in row))
    print()


def make_tensor(picture, size=224):
    """Resize, scale to 0..1, normalise, and reorder to channels x height x width."""
    resized = picture.resize((size, size))                      # the model expects a fixed size
    scaled = np.asarray(resized, dtype=np.float32) / 255.0      # 0..255 -> 0..1
    normalised = (scaled - IMAGENET_MEAN) / IMAGENET_STD        # centre each channel around 0
    tensor = np.transpose(normalised, (2, 0, 1))                # height x width x channel -> channel x height x width
    print("Step 2: the picture becomes a tensor")
    print(f"  shape (channels, height, width): {tuple(tensor.shape)}")
    print(f"  after scaling and normalising: smallest {tensor.min():.2f}, largest {tensor.max():.2f}, mean {tensor.mean():.2f}")
    print()
    return tensor


def classify(tensor):
    """Run ResNet-18 on the tensor and print stage shapes and the top 5 labels."""
    try:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError:
        print("Step 3 skipped: install the optional packages with  pip install torch torchvision")
        return

    print("Step 3: a model turns the tensor into scores")
    weights = ResNet18_Weights.DEFAULT                 # learned parameters trained on ImageNet
    model = resnet18(weights=weights).eval()           # eval(): switch off training-only behaviour
    parameters = sum(p.numel() for p in model.parameters())
    print(f"  model: ResNet-18, {parameters:,} learned parameters")

    # Record the output shape of every stage with small hooks.
    shapes = []
    stages = [("first convolution", model.conv1), ("pooling", model.maxpool), ("stage 1", model.layer1),
              ("stage 2", model.layer2), ("stage 3", model.layer3), ("stage 4", model.layer4),
              ("average pooling", model.avgpool), ("final layer", model.fc)]
    hooks = [m.register_forward_hook(lambda mod, inp, out, n=name: shapes.append((n, tuple(out.shape[1:]))))
             for name, m in stages]

    batch = torch.from_numpy(tensor).unsqueeze(0)      # add a batch dimension: 1 x 3 x 224 x 224
    with torch.no_grad():                              # no learning here, only a forward pass
        scores = model(batch)[0]
    for hook in hooks:
        hook.remove()
    for name, shape in shapes:
        print(f"    after {name:18s}: {' x '.join(str(s) for s in shape)}")

    # Softmax turns the 1,000 scores into percentages, as in the video.
    percentages = torch.softmax(scores, dim=0) * 100
    top = torch.topk(percentages, 5)
    labels = weights.meta["categories"]
    print("  top 5 answers:")
    for value, index in zip(top.values, top.indices):
        print(f"    {labels[int(index)]:28s}{float(value):6.1f} percent")


def main():
    """Read the command line, open the picture and run the three steps."""
    parser = argparse.ArgumentParser(description="Follow a picture from pixels to a label.")
    parser.add_argument("picture", nargs="?", default=DEFAULT_PICTURE, help="path to a JPEG or PNG picture")
    parser.add_argument("--no-model", action="store_true", help="stop after the numbers and the tensor")
    args = parser.parse_args()

    picture = Image.open(args.picture).convert("RGB")  # force 3 channels, even for grey or transparent files
    show_the_numbers(picture)
    tensor = make_tensor(picture)
    if not args.no_model:
        classify(tensor)


if __name__ == "__main__":
    main()
