"""worked_examples.py : every small number that the video calculates by hand. Needs only NumPy.

What to expect: the output is in the README of this folder.
"""
import numpy as np

print("1. The same cup, seen by the second camera and told as the first camera sees it")
second_camera = np.array([2.0, 0.0, 0.0])          # it stands 2 metres to the right, and looks in the same direction
cup = np.array([-1.0, 0.0, 3.0])                   # 1 metre to its left, 3 metres in front of it
print("   right, down, front:", cup + second_camera)

print("2. Pause and try: the tree")
print("   right, down, front:", np.array([1.0, 0.0, 6.0]) + np.array([3.0, 0.0, 0.0]))

print("3. A pointmap knows the lens")
pixels, right, front = 200, 1.0, 4.0
print("   focal length = %d x %.0f / %.0f = %.0f pixels" % (pixels, front, right, pixels * front / right))

print("4. DUSt3R looks at pairs. How many pairs?")
for photos in (2, 8, 10, 100):
    print("   %3d photos -> %4d pairs" % (photos, photos * (photos - 1) // 2))

print("5. Is it good to be sure? Confidence x mistake, minus a small bonus, 0.2 x log(confidence)")
for mistake in (2.0, 0.01):
    for sure in (1.0, 3.0):
        bonus = .2 * np.log(sure)
        print("   mistake %.2f, confidence %.0f -> %.2f - %.2f = %5.2f" % (mistake, sure, sure * mistake, bonus, sure * mistake - bonus))

print("6. How many looks? Every photo has 1000 squares")
for photos in (10, 100):
    frame, everything = photos * 1000 ** 2, (photos * 1000) ** 2
    print("   %3d photos: frame attention %5d million, global attention %6d million, %3d times as many"
          % (photos, frame / 1e6, everything / 1e6, everything / frame))

print("7. The shapes for alternating attention")
x = np.zeros((10, 1000, 128))                      # 10 photos, 1000 squares, 128 numbers
print("   frame :", x.shape, " every photo is its own group")
print("   global:", x.reshape(1, 10 * 1000, 128).shape, " one long list")
