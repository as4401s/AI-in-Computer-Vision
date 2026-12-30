"""worked_examples.py : every small number that the video calculates by hand.

What it needs:   numpy
"""
import numpy as np

print("1. Blur: every pixel becomes the mean of itself and its two neighbours")
line = np.array([0, 0, 9, 0, 0])
print(f"   {line} becomes {np.convolve(line, [1, 1, 1], 'same') // 3}")

print("2. Too few pixels: 4 x 4 pixels become one")
eye = np.array([[162, 166, 156, 139], [140, 128, 124, 116], [99, 90, 76, 65], [63, 51, 39, 33]])     # a piece of the cat photo
print(f"   {eye.size} numbers go in, and one is left: {eye.mean():.0f}")

print("3. PSNR = 10 x log(255 x 255 / the mean of the mistakes)")
for mean in (65, 650):
    print(f"   mean of the mistakes {mean}: {255 * 255:,} / {mean} = {255 * 255 / mean:,.0f}, and that is {10 * np.log10(255 * 255 / mean):.0f} decibels")

print("4. The mean cleans, because the mistakes cancel out")
print(f"   the mean of the nine noisy pixels is {np.mean([118, 84, 103, 91, 109, 97, 106, 88, 104]):.0f}")

print("5. DnCNN looks for the noise, and we take it away")
print(f"   130 - 12 = {130 - 12}")

print("6. Noise2Noise: the best answer for noisy answers is their mean")
answers = np.array([8, 12, 11, 9])
print(f"   ({' + '.join(map(str, answers))}) / {len(answers)} = {answers.mean():.0f}")
guesses = np.arange(6, 15)
print(f"   the guess with the smallest mistake is {guesses[np.argmin([((answers - g) ** 2).mean() for g in guesses])]}")

print("7. Super-resolution: many large pictures give the same small pixel")
for block in ([10, 10, 10, 10], [20, 0, 0, 20], [0, 40, 0, 0]):
    print(f"   the mean of {block} is {np.mean(block):.0f}")

print("8. Data consistency: where the scanner has measured, the measurement wins")
for name, network, scanner in (("measured", 7, 5), ("a gap", 3, None), ("pause and try, first place", 4, 9), ("pause and try, second place", 6, None)):
    print(f"   {name}: the network says {network}, the scanner says {'nothing' if scanner is None else scanner}. We take {network if scanner is None else scanner}")
