"""
worked_examples.py - every number we worked by hand in Video 1, computed by code.

What it does
    Reproduces the small calculations from "AI in Computer Vision 1: How Computers See":
      1. how many numbers a picture holds (pixels x channels),
      2. one convolution: a 3 x 3 filter sliding over a 5 x 5 patch,
      3. scores to percentages with softmax, then the decision rule "act above 80 percent",
      4. box overlap (IoU) for two boxes of area 24 that overlap by 16.

What it needs
    Python 3.9 or newer and NumPy (pip install numpy). Nothing else, no pictures, no internet.

What to expect
    Plain text printed to the terminal. The expected output is listed in the part README,
    so you can compare line by line.

How to play with it
    Change one number at a time (a pixel value, a weight, a box corner) and run it again.
"""

import numpy as np


# ---------------------------------------------------------------------------
# 1. A picture is a grid of numbers
# ---------------------------------------------------------------------------
def count_numbers_in_picture(height, width, channels):
    """Return how many numbers a picture holds: height x width x channels."""
    return height * width * channels


def section_picture_size():
    """Print the two size examples from the video."""
    print("1. How many numbers does a picture hold?")
    # A tiny colour picture: 10 columns and 5 rows, with 3 colour channels (red, green, blue).
    # The video writes its shape as 3 x 10 x 5; the order of the three numbers does not change the product.
    tiny = count_numbers_in_picture(height=5, width=10, channels=3)
    print(f"   colour picture, 10 x 5 pixels, 3 channels: {tiny} numbers")
    # A typical phone photo: 4,000 x 3,000 pixels with 3 channels.
    phone = count_numbers_in_picture(height=3000, width=4000, channels=3)
    print(f"   phone photo, 4,000 x 3,000 pixels, 3 channels: {phone:,} numbers")
    print()


# ---------------------------------------------------------------------------
# 2. One convolution by hand
# ---------------------------------------------------------------------------
def convolve_valid(image, kernel):
    """Slide `kernel` over `image` (no padding, step 1) and return the output grid.

    At every position we multiply the window and the kernel number by number and add
    everything up. Deep learning libraries call this operation "convolution" even though
    strictly it is cross-correlation (the kernel is not flipped).
    """
    kernel_height, kernel_width = kernel.shape
    out_height = image.shape[0] - kernel_height + 1
    out_width = image.shape[1] - kernel_width + 1
    output = np.zeros((out_height, out_width), dtype=float)
    for row in range(out_height):
        for col in range(out_width):
            window = image[row:row + kernel_height, col:col + kernel_width]
            output[row, col] = np.sum(window * kernel)
    return output


def section_convolution():
    """A 5 x 5 patch with a dark-to-bright edge, and a filter that responds to such edges."""
    print("2. One convolution: a 3 x 3 filter over a 5 x 5 patch")
    # Every row of the patch is the same: dark, dark, dark, bright, bright (0 = dark, 9 = bright).
    patch = np.array([[0, 0, 0, 9, 9]] * 5, dtype=float)
    # An edge filter: it subtracts what is on its left from what is on its right.
    edge_filter = np.array([[-1, 0, 1]] * 3, dtype=float)
    result = convolve_valid(patch, edge_filter)
    print("   patch (rows):")
    for row in patch:
        print("     ", " ".join(f"{int(v)}" for v in row))
    print("   filter (rows): [-1 0 1] repeated 3 times")
    print("   output grid (3 x 3):")
    for row in result:
        print("     ", " ".join(f"{int(v):2d}" for v in row))
    print("   Each output row reads [0, 27, 27]: zero where the window is flat,")
    print("   large where the window sits on the edge.")
    print()


# ---------------------------------------------------------------------------
# 3. Scores, softmax and a decision
# ---------------------------------------------------------------------------
def softmax(scores):
    """Turn a list of scores into probabilities that add up to 1.

    We subtract the largest score first; the answer is the same, but the numbers
    stay small and the calculation never overflows.
    """
    scores = np.asarray(scores, dtype=float)
    shifted = scores - scores.max()
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum()


def section_scores_to_answers():
    """Reproduce the cat / car / parcel example from the video."""
    print("3. From pixels to scores to percentages")
    # Four pixel values (a tiny 'picture' squeezed into a list), each between 0 and 1.
    pixels = np.array([0.8, 0.2, 0.6, 0.4])
    # One weight list per class. These are the model's parameters (invented for the lesson).
    weights = {
        "cat": np.array([1.5, 0.5, 1.0, 0.0]),
        "car": np.array([0.5, 1.0, 0.5, 0.25]),
        "parcel": np.array([-0.5, 0.5, 0.0, 0.5]),
    }
    # A score is the weighted sum of the pixels: multiply each pixel by its weight and add up.
    scores = {name: float(np.dot(w, pixels)) for name, w in weights.items()}
    for name, value in scores.items():
        print(f"   score for {name:6s}: {value:5.2f}")
    # Softmax turns the three scores into percentages that add up to 100.
    probabilities = softmax(list(scores.values()))
    for name, p in zip(scores, probabilities):
        print(f"   {name:6s}: {100 * p:4.0f} percent")
    best = max(zip(scores, probabilities), key=lambda pair: pair[1])
    print(f"   top-1 answer: {best[0]}")
    # The second softmax example from the video: scores 2.0, 1.0 and 0.1.
    second = softmax([2.0, 1.0, 0.1])
    print("   scores 2.0, 1.0, 0.1 give", ", ".join(f"{100 * p:.0f} percent" for p in second))
    # A decision step turns the top percentage into an action.
    top_percent = 100 * best[1]
    threshold = 80  # act on our own only above 80 percent (the rule used in the video)
    action = "send to the sorting robot" if top_percent > threshold else "ask a person for a quick look"
    print(f"   decision rule 'act above {threshold}': top = {top_percent:.0f} percent -> {action}")
    print()


# ---------------------------------------------------------------------------
# 4. Box overlap: intersection over union
# ---------------------------------------------------------------------------
def box_area(box):
    """Area of a box given as (left, top, right, bottom)."""
    left, top, right, bottom = box
    return max(0, right - left) * max(0, bottom - top)


def iou(box_a, box_b):
    """Intersection over union of two boxes: overlap area divided by combined area."""
    overlap = (max(box_a[0], box_b[0]), max(box_a[1], box_b[1]),
               min(box_a[2], box_b[2]), min(box_a[3], box_b[3]))
    overlap_area = box_area(overlap)
    union_area = box_area(box_a) + box_area(box_b) - overlap_area
    return overlap_area, union_area, overlap_area / union_area


def section_iou():
    """Two 6 x 4 boxes, the second shifted 2 cells to the right."""
    print("4. Box overlap (IoU)")
    correct_box = (0, 0, 6, 4)   # left, top, right, bottom: 6 wide, 4 high, area 24
    model_box = (2, 0, 8, 4)     # the same size, moved 2 to the right
    overlap_area, union_area, score = iou(correct_box, model_box)
    print(f"   box A area = {box_area(correct_box)}, box B area = {box_area(model_box)}")
    print(f"   overlap = {overlap_area}, union = 24 + 24 - {overlap_area} = {union_area}")
    print(f"   IoU = {overlap_area} / {union_area} = {score}")
    print()


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    section_picture_size()
    section_convolution()
    section_scores_to_answers()
    section_iou()
