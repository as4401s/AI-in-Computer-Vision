"""worked_examples.py : all numbers of the video that you can repeat by hand.

What it needs:   only numpy
What to expect:  one second. The size of a first blob, one learning step for a colour, the loss, a split blob,
                 and what an opacity reset does.
"""
import numpy as np

print("1. the size of a first blob: its three neighbours are 2, 3 and 4 centimetres away")
away = np.array([2., 3., 4.])
print("   root of the mean square: %.1f centimetres" % np.sqrt((away ** 2).mean()))

print("2. which way must the colour go? one pixel, one blob with an opacity of 50 percent, in front of black")
opacity, colour, photo, speed = .5, .4, .5, .8
for step in range(1, 5):
    picture = opacity * colour
    mistake = picture - photo
    pull = 2 * mistake * opacity                            # how the squared mistake changes with the colour
    print("   step %d: colour %.2f, picture %.2f, photo %.2f, mistake %+.2f, pull %+.2f" % (step, colour, picture, photo, mistake, pull))
    colour -= speed * pull

print("3. the loss: the mean difference is 0.05, and the similarity (SSIM) is 0.8")
print("   0.8 x 0.05 + 0.2 x (1 - 0.8) = %.2f + %.2f = %.2f" % (.8 * .05, .2 * (1 - .8), .8 * .05 + .2 * (1 - .8)))

print("4. split: a blob with a size of 16 centimetres becomes two blobs with 16 / 1.6 = %.0f centimetres" % (16 / 1.6))

print("5. opacity reset: every blob goes down to at most 1 percent")
for before in (.90, .60, .03, .008):
    after = min(before, .01)
    print("   %.1f %%  ->  %.1f %%" % (100 * before, 100 * after))
print("   the photos pull the needed ones up again, the others stay below 0.5 percent and are removed")

print("6. the number of blobs grows fast: 100 thousand blobs, and 10 percent of them are copied every time")
blobs = 100_000
for time in range(1, 6):
    blobs = round(blobs * 1.1)
    print("   after %d times: %d" % (time, blobs))
