"""worked_examples.py : every small number that the video calculates by hand.

What it needs:   only numpy
What to expect:  the numbers of the video, one block for every idea (see README.md)

  python worked_examples.py
"""
import numpy as np


def title(text):
    print("\n" + text)


title("How long is one? (the scale of the map)")
ruler, network = 1.36, .65                                  # the same two markers: in metres, and in the numbers of the network
unit = ruler / network
print(f"  {ruler} m / {network} = {unit:.1f}, so one unit of the network is {unit:.1f} m long")

title("All photos vote for a name (the sum of 'how sure' over all photos)")
votes = {"white mug": 4.67, "blue bowl": 1.32, "red flower pot": .45}
photos = 29
best = max(votes, key=votes.get)
print(f"  the winner is: {best}. It's the wrong name, but on average the photos are only {votes[best] / photos:.2f} sure")
print(f"  the dinosaur: {28.95 / 46:.2f} sure, in 46 photos. So below 0.3, we ask the language model")

title("One blob gets a name")
seen = ["mug", "mug", None, "mug"]                          # in photo 3, the dinosaur stands in front of it
counts = [s for s in seen if s]
print(f"  {len(counts)} photos count, and {counts.count('mug')} of them say: mug")

title("What goes up the stairs?")
pictures = 48 * 960 * 540 * 3
blobs = 121_772 * (3 + 3 + 4 + 3 + 1)                       # place, size, turn, colour, and how solid it is
print(f"  48 photos:       {pictures / 1e6:5.1f} million numbers")
print(f"  121,772 blobs:   {blobs / 1e6:5.1f} million numbers, {3 + 3 + 4 + 3 + 1} for each blob")
print(f"  the scene graph:  10 things with a name, a place and a size: {10 * 6} numbers")

title("How far is it from the mug to the clock?")
back, side = 9, 30                                          # the two closest points, in centimetres
print(f"  {back} x {back} = {back * back},  {side} x {side} = {side * side},  together {back * back + side * side}")
print(f"  the root of {back * back + side * side} is {np.hypot(back, side):.0f} centimetres")

title("How much room does the arm need?")
speed, stop, error, closest = 40, .1, 1, 6.5                # cm per second, seconds, cm, cm
print(f"  {speed} x {stop} = {speed * stop:.0f} cm until it stops, plus {error} cm for the map: {speed * stop + error:.0f} cm")
print(f"  the closest thing is {closest} cm away: {'free' if closest >= speed * stop + error else 'not free'}")

title("Three floors, and every floor is right 9 times out of 10")
print(f"  0.9 x 0.9 x 0.9 = {.9 ** 3:.2f}")

title("Quiz 1: the corridor")
unit = 2 / .5
print(f"  2 m / 0.5 = {unit:.0f} m for one unit, and 1.5 x {unit:.0f} = {1.5 * unit:.0f} m")

title("Quiz 2: how much room does the robot need?")
print(f"  50 x 0.2 + 2 = {50 * .2 + 2:.0f} cm")
