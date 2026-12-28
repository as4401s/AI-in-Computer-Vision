"""All small numbers that the video calculates by hand. Needs only NumPy.

Run it:          python worked_examples.py
What to expect:  ten short examples, with the same numbers as in the video
"""
import numpy as np

print("1. A small heatmap: where is the elbow?")
heat = np.array([[0, 0, 1, 0, 0], [0, 1, 4, 2, 0], [1, 3, 9, 5, 1], [0, 1, 4, 2, 0], [0, 0, 1, 0, 0]]) / 10
row, column = np.unravel_index(heat.argmax(), heat.shape)
print(f"   the highest value is {heat.max()} in column {column}, row {row}")

print("\n2. Back to the big picture: one square of the heatmap is four pixels wide")
print(f"   column 20, row 30:  20 * 4 = {20 * 4} pixels to the right, 30 * 4 = {30 * 4} pixels down")

print("\n3. A target for learning: a soft hill around the right place, with a width of 2 squares")
for d in (0, 1, 2, 4, 6):
    print(f"   {d} squares away: {np.exp(-d ** 2 / (2 * 2 ** 2)):.2f}")

print("\n4. Top-down or bottom-up? 10 milliseconds to find the people, 20 for every person; or 60 for the whole picture")
for people in (1, 2, 3, 10):
    print(f"   {people:2d} people:  top-down {10 + 20 * people:3d} ms   bottom-up  60 ms")

print("\n5. Bottom-up: whose elbow is it? Every shoulder gets the elbow with the best line between them")
line = np.array([[.9, .2], [.1, .8]])                                      # rows: shoulders A and B, columns: elbows 1 and 2
print(f"   A-1 and B-2: {line[0, 0]} + {line[1, 1]} = {line[0, 0] + line[1, 1]:.1f}    "
      f"A-2 and B-1: {line[0, 1]} + {line[1, 0]} = {line[0, 1] + line[1, 0]:.1f}")

print("\n6. The angle of a knee from three points: hip, knee, ankle")
hip, knee, ankle = np.array([0., 0.]), np.array([0., 4.]), np.array([3., 4.])
a, b = hip - knee, ankle - knee
angle = np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
print(f"   hip {hip}, knee {knee}, ankle {ankle}: {angle:.0f} degrees")

print("\n7. One picture hides the depth: a forearm of 30 centimetres looks only 18 centimetres long")
print(f"   so its end is {np.sqrt(30 ** 2 - 18 ** 2):.0f} centimetres nearer, or {np.sqrt(30 ** 2 - 18 ** 2):.0f} centimetres farther away")

print("\n8. SlowFast: 64 pictures of a film, two pathways")
print(f"   slow: every 16th picture, 64 / 16 = {64 // 16}    fast: every 2nd picture, 64 / 2 = {64 // 2}, eight times as many")
print("   but the fast pathway has only one eighth of the channels: 256 / 8 =", 256 // 8)

print("\n9. When does an action start? A window of 2 seconds moves on by 1 second")
sure = np.array([.1, .2, .7, .9, .8, .3, .1])
on = np.where(sure > .5)[0]
print(f"   sure of 'falling': {sure}   over one half: windows {on[0]} to {on[-1]}, so from second {on[0]} to second {on[-1] + 2}")

print("\n10. How good is the answer in time? Truth: second 2 to 6. Answer: second 3 to 7")
both, all_ = min(6, 7) - max(2, 3), max(6, 7) - min(2, 3)
print(f"   both together {both} seconds, all together {all_} seconds: {both} / {all_} = {both / all_:.1f}")

print("\n11. Pause and try, one: the brightest square is in column 10 and row 25, one square is 4 pixels wide")
print(f"   10 x 4 = {10 * 4} pixels to the right, 25 x 4 = {25 * 4} pixels down")

print("\n12. Pause and try, two. Truth: second 10 to 14. Answer: second 12 to 16")
both, all_ = min(14, 16) - max(10, 12), max(14, 16) - min(10, 12)
print(f"   both together {both} seconds, all together {all_} seconds: {both} / {all_} = {both / all_:.2f}, less than one half")
