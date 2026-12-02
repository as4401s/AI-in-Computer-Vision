"""
camera_pipeline_shapes.py - the camera pipeline of Video 2, block by block, with shapes and counts.

What it does
    Simulates what happens between the light of a scene and the picture file, in the order the
    video draws it:
        scene light -> lens and sensor (colour-filter mosaic, 12-bit numbers)
        -> image signal processor: demosaicing -> white balance -> colour matrix -> gamma -> 8-bit picture
    After every block it prints the shape of the tensor, how many numbers it holds and how many
    tunable numbers the block has. At the end it checks how close the demosaiced picture is to the truth.
    It uses a photograph as the "scene", so you can see exactly what the mosaic throws away and the
    processor has to estimate.

What it needs
    Python 3.9 or newer, numpy and pillow (pip install numpy pillow).
    The sample photo is ../data/cat.jpg (CC0, scikit-image sample data). Use your own with --image.

What to expect
    About 25 lines of text; compare with the expected output in the part README.
    Add --save some_folder to write the mosaic and the final picture so you can look at them.

Simplified: a real camera has more stages (black level, lens shading, noise reduction, sharpening,
tone mapping, compression), and many phones add neural-network stages.
"""

import argparse
import os

import numpy as np
from PIL import Image

FULL_WELL_ELECTRONS = 10_000          # the most electrons one pixel can hold (example sensor)
ADC_BITS = 12                         # the analogue-to-digital converter writes numbers from 0 to 4095
GAIN_DN_PER_ELECTRON = (2 ** ADC_BITS - 1) / FULL_WELL_ELECTRONS   # about 0.41 digital numbers per electron
LIGHT_TINT = np.array([0.55, 1.0, 0.80])   # a warm lamp: less blue and red light reaches the sensor than green
COLOUR_MATRIX = np.array([[1.5, -0.3, -0.2],     # nine tunable numbers; every row adds to 1 so grey stays grey
                          [-0.2, 1.4, -0.2],
                          [0.0, -0.4, 1.4]])
GAMMA = 2.2                           # the brightness curve of the picture file


def report(name, array, tunable=0, note=""):
    """Print one line: block name, tensor shape, how many numbers it holds, how many tunable numbers the block has."""
    shape = "[" + ", ".join(str(s) for s in array.shape) + "]"
    print(f"   {name:<24s} shape {shape:<16s} {array.size:>10,} numbers   tunable {tunable:>2d}  {note}")


def bayer_masks(h, w):
    """Boolean masks of where red, green and blue sit in the RGGB pattern: each 2 x 2 block holds R G / G B."""
    rows, cols = np.mgrid[0:h, 0:w]
    red = (rows % 2 == 0) & (cols % 2 == 0)
    blue = (rows % 2 == 1) & (cols % 2 == 1)
    green = ~(red | blue)
    return red, green, blue


def convolve3x3(img, kernel):
    """Slide a 3 x 3 kernel over a 2D array (edges repeated). Plain NumPy, no other library."""
    padded = np.pad(img, 1, mode="edge")
    out = np.zeros_like(img, dtype=float)
    for dy in range(3):
        for dx in range(3):
            out += kernel[dy, dx] * padded[dy:dy + img.shape[0], dx:dx + img.shape[1]]
    return out


def demosaic_bilinear(mosaic, masks):
    """Fill in the two missing colours at every pixel by averaging the nearest pixels that did measure them."""
    red, green, blue = masks
    k_green = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4.0      # a missing green: average of 4 green neighbours
    k_rb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4.0         # a missing red or blue: average of 2 or 4 neighbours
    channels = []
    for mask, kernel in ((red, k_rb), (green, k_green), (blue, k_rb)):
        # Convolving the masked mosaic gives sums of neighbours; the kernel weights already normalise the sum
        # because exactly the right number of neighbours carry the colour in this pattern.
        channels.append(convolve3x3(np.where(mask, mosaic, 0.0), kernel))
    return np.stack(channels, axis=0)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Camera pipeline with shapes and counts")
    parser.add_argument("--image", default=os.path.join(here, "..", "data", "cat.jpg"), help="photo used as the scene")
    parser.add_argument("--save", default=None, help="folder to write the mosaic and the final picture")
    args = parser.parse_args()

    rgb8 = np.array(Image.open(args.image).convert("RGB"))                  # [H, W, 3] unsigned bytes
    h, w, _ = rgb8.shape
    print(f"Scene: {os.path.basename(args.image)}, {w} x {h} pixels\n")
    print("Block by block (shape, numbers held, tunable numbers):")

    # Scene light: the photo is gamma-coded, so undo the curve to get numbers proportional to light.
    scene = (rgb8.astype(float).transpose(2, 0, 1) / 255.0) ** GAMMA        # [3, H, W], proportional to light
    report("scene light", scene, note="what the lens delivers (before the warm lamp tint)")

    # Lens and warm lamp: the sensor sees the scene through the lamp's colour.
    tinted = scene * LIGHT_TINT[:, None, None]
    report("lens + lamp tint", tinted, note="focal length and distortion act here")

    # Sensor: every pixel sits behind ONE colour filter (RGGB), collects electrons, and the converter writes one number.
    masks = bayer_masks(h, w)
    electrons = np.zeros((h, w))
    for channel, mask in enumerate(masks):
        electrons[mask] = tinted[channel][mask] * FULL_WELL_ELECTRONS      # electrons proportional to light
    mosaic = np.round(electrons * GAIN_DN_PER_ELECTRON)                    # 12-bit numbers, 0 to 4095
    report("colour-filter sensor", mosaic, tunable=1, note=f"one colour per pixel; gain {GAIN_DN_PER_ELECTRON:.2f} DN per electron")
    n_red, n_green, n_blue = (int(m.sum()) for m in masks)
    print(f"      measured: {n_green:,} green ({100 * n_green / (h * w):.0f}%), {n_red:,} red ({100 * n_red / (h * w):.0f}%), "
          f"{n_blue:,} blue ({100 * n_blue / (h * w):.0f}%)")

    # Image signal processor, stage 1: demosaicing.
    demosaiced = demosaic_bilinear(mosaic, masks)
    report("demosaicing", demosaiced, note=f"{3 * h * w - h * w:,} of these numbers are estimated")
    truth = tinted * FULL_WELL_ELECTRONS * GAIN_DN_PER_ELECTRON            # what a three-colour sensor would have measured
    error = np.abs(demosaiced - truth)
    print(f"      mean absolute difference from the true values: {error.mean():.1f} of 4095 ({100 * error.mean() / 4095:.2f}%)")

    # Stage 2: white balance, one gain per channel, here from the 'grey world' idea (the average colour should be grey).
    means = demosaiced.mean(axis=(1, 2))
    gains = means[1] / means
    balanced = demosaiced * gains[:, None, None]
    report("white balance", balanced, tunable=3, note=f"gains R {gains[0]:.2f}, G {gains[1]:.2f}, B {gains[2]:.2f}")

    # Stage 3: colour matrix, a 3 x 3 matrix mixing the three channels at every pixel.
    mixed = np.einsum("ij,jhw->ihw", COLOUR_MATRIX, balanced)
    report("colour matrix", mixed, tunable=9, note="3 x 3 = 9 numbers")

    # Stage 4: gamma, a brightness curve that spends more of the 256 levels on darker tones.
    linear = np.clip(mixed / (2 ** ADC_BITS - 1), 0.0, 1.0)
    picture = np.round(255 * linear ** (1 / GAMMA)).astype(np.uint8)
    report("gamma + 8-bit picture", picture, tunable=1, note="what the file stores")

    tunable_isp = 3 + 9 + 1
    print(f"\nTunable numbers in the processor: 3 gains + 9 matrix entries + 1 gamma = {tunable_isp}")
    print(f"Mid-tone check: 0.18 of the light -> {round(255 * 0.18 ** (1 / GAMMA))} of 255 after gamma")
    print(f"Numbers measured: {h * w:,}; numbers in the picture: {picture.size:,}")

    if args.save:
        os.makedirs(args.save, exist_ok=True)
        # Show the mosaic as a coloured grid: each pixel painted with the one colour it measured.
        vis = np.zeros((h, w, 3))
        for channel, mask in enumerate(masks):
            vis[..., channel][mask] = mosaic[mask] / (2 ** ADC_BITS - 1)
        Image.fromarray((255 * vis ** (1 / GAMMA)).astype(np.uint8)).save(os.path.join(args.save, "mosaic.png"))
        Image.fromarray(picture.transpose(1, 2, 0)).save(os.path.join(args.save, "final.png"))
        print(f"Saved mosaic.png and final.png in {args.save}")


if __name__ == "__main__":
    main()
