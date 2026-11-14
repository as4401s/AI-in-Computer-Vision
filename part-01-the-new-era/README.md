# Part 1: The New Era of Computer Vision

This small example explains how a representation can keep one useful distinction while losing another. It uses four colored image regions and exact numbers that we can check ourselves. It does not train or run a neural network, download a model, or call an external service.

## Run the Example

Use Python 3.12 and install the two packages from the repository root:

```sh
python3 -m pip install -r requirements.txt
python3 part-01-the-new-era/patch_tokens_demo.py
```

The example was tested with Python 3.12.14, NumPy 2.3.5, and Pillow 13.0.0 on an arm64 Mac. No GPU is needed.

## What the Code Does

- Creates a 32 × 32 RGB image with red, green, blue, and white quadrants.
- Divides it into four 16 × 16 patches in top-left, top-right, bottom-left, bottom-right order.
- Averages the RGB channels within each patch, producing an array with shape `[1, 4, 3]` after adding a batch dimension.
- Applies a simple hand-written rule to find the red region, then makes a pixel mask and a bounding box.
- Swaps the red and blue quadrants to show that a whole-image mean loses their locations.
- Compares vertical and horizontal black-and-white patterns that have the same patch mean, exposing another limitation.

The script prints its actual results and saves generated images, arrays, and `results.json` in the repository-root `data/` folder. That folder is ignored by Git and is created when you run the example.

## What You Should See

The four ordered RGB summaries are:

```text
[255,   0,   0]
[  0, 255,   0]
[  0,   0, 255]
[255, 255, 255]
```

The original and swapped images have the same whole-image mean: `[127.5, 127.5, 127.5]`. Their ordered patch summaries differ. The two black-and-white failure patterns also share this mean, with a descriptor distance of `0.0`, even though their pixels differ.

The red-region rule selects 256 pixels. Its box is `[0, 0, 16, 16]`, using `[left, top, right, bottom]` with exclusive right and bottom boundaries.

These are hand-designed color features. They illustrate representations and task interfaces; they are not learned DINOv3 features or evidence of object recognition. The DINOv3 token-count arithmetic in the output is a separate documented-shape illustration, marked `not_run`.

## Try It Yourself

Exchange the two right-hand quadrants. Predict what will happen to the whole-image mean and the ordered patch summaries, then change a copy of the code to check your answer.
