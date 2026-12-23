"""A raw picture goes through the whole line: one number per pixel in, a finished photo out.

What it does : takes real, unprocessed numbers from a camera sensor and runs the steps of the video:
               demosaicing, white balance, colour matrix, gamma. It saves a picture after every step.
What it needs: NumPy and Pillow
What to expect: five pictures in the folder "steps"; the last one looks like a normal photo
Run          : python code/raw_to_photo.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
data = np.load(HERE.parent / "data" / "raw_crop.npz")
raw = data["raw"].astype(float)       # one number per pixel, 0 to 4095
gain = data["white_balance"]          # how much to multiply red, green and blue
matrix = data["colour_matrix"]        # the small 3 x 3 table that cleans the colours
bright = float(data["brightness"])    # one factor for the whole picture, so that we can see something
out = Path("steps")
out.mkdir(exist_ok=True)


def spread(a, weights):
    """Add up each pixel and its eight neighbours, each with its own weight."""
    p = np.pad(a, 1)
    total = np.zeros_like(a)
    for i in range(3):
        for j in range(3):
            total += weights[i][j] * p[i:i + a.shape[0], j:j + a.shape[1]]
    return total


def gamma(light):
    """Bend the scale for our eyes: dark areas get more numbers (the curve of normal photos, sRGB)."""
    light = np.clip(light, 0, 1)
    return np.where(light <= 0.0031308, 12.92 * light, 1.055 * np.maximum(light, 1e-6) ** (1 / 2.4) - 0.055)


def save(name, picture, say):
    """Write a picture with 8 bits per number and print what it is."""
    Image.fromarray((np.clip(picture, 0, 1) * 255).round().astype(np.uint8)).save(out / name)
    print(f"{name:22s} {str(picture.shape):16s} {say}")


light = raw / 4095 * bright
save("1_raw.png", light, "one number per pixel, no colour")

# Demosaicing: put every number into the layer of its colour, then fill the gaps with the neighbours.
red, green, blue = np.zeros_like(raw), np.zeros_like(raw), np.zeros_like(raw)
red[0::2, 0::2] = light[0::2, 0::2]
green[0::2, 1::2] = light[0::2, 1::2]
green[1::2, 0::2] = light[1::2, 0::2]
blue[1::2, 1::2] = light[1::2, 1::2]
cross = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4       # green: the four neighbours
square = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4      # red and blue: two or four neighbours
colour = np.dstack([spread(red, square), spread(green, cross), spread(blue, square)])
save("2_demosaiced.png", colour, "three numbers per pixel, with a green shade")

balanced = np.clip(colour * gain, 0, 1)
save("3_white_balance.png", balanced, f"red x {gain[0]:.2f}, blue x {gain[2]:.2f}")

clean = np.clip(balanced @ matrix.T, 0, 1)
save("4_colour_matrix.png", clean, "each colour mixed with the small table")

photo = gamma(clean)
save("5_gamma.png", photo, "the finished photo")

grey = 0.18                            # a grey card sends back 18 percent of the light
print(f"\ngrey card: {grey * 255:.0f} without gamma, {float(gamma(np.array(grey))) * 255:.0f} with gamma")
print(f"a number twice as large (118 to 236) means {((236 / 255 + .055) / 1.055) ** 2.4 / grey:.1f} times the light")
