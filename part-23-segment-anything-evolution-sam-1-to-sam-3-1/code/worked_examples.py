"""Every small number that the video calculates by hand.

What it needs:   numpy
What to expect:  ten short examples, in the order of the video
"""
import numpy as np


def title(n, text):
    """Prints the headline of one example."""
    print(f"{n}. {text}")


def sigmoid(x):
    """Turns any number into a certainty between 0 and 1."""
    return 1 / (1 + np.exp(-x))


def softmax(x):
    """Turns scores into shares that add up to 1."""
    e = np.exp(np.array(x, float))
    return e / e.sum()


if __name__ == "__main__":
    title(1, "The image encoder: how many places, and how many numbers?")
    side = 1024 // 16
    print(f"   1024 / 16 = {side}     {side} x {side} = {side * side:,} places, 256 numbers each: {side * side * 256:,}")

    title(2, "Does this place belong to the thing? Compare two short lists")
    thing = np.array([1, 2])
    for name, place in (("on the thing", [3, 1]), ("next to it", [-2, 0])):
        s = thing @ np.array(place)
        print(f"   {name:13s} {thing[0]} x {place[0]:2d} + {thing[1]} x {place[1]} = {s:2d}     certainty {sigmoid(s):.2f}")

    title(3, "Slow once, then fast: 6.8 seconds for the photo, 0.07 seconds for a click, ten clicks")
    print(f"   everything again for every click: 10 x (6.8 + 0.07) = {10 * 6.87:.1f} s     SAM: 6.8 + 10 x 0.07 = {6.8 + .7:.1f} s")

    title(4, "Winner takes all: three answers, one truth, and the loss of every answer")
    loss = np.array([.50, .35, .08])
    print(f"   losses {loss}: the smallest one is {loss.min():.2f}, so only answer {loss.argmin() + 1} learns")
    print(f"   the mean of all three would be {loss.mean():.2f}, and all three would learn the same thing")

    title(5, "Pause and try: 7 seconds for the photo, 0.1 seconds for a click, twenty clicks")
    print(f"   7 + 20 x 0.1 = {7 + 20 * .1:.0f} seconds")

    title(6, "A click on every place: 32 x 32 clicks, three answers each")
    print(f"   32 x 32 = {32 * 32:,} clicks     x 3 = {32 * 32 * 3:,} answers")

    title(7, "Memory attention: one place of the new picture asks three notes")
    scores, seen = [2, 1, 0], np.array([10, 20, 60])
    share = softmax(scores)
    print(f"   scores {scores} -> shares {share.round(2)}")
    print(f"   notes {seen}: " + " + ".join(f"{a:.2f} x {b}" for a, b in zip(share, seen)) + f" = {share @ seen:.1f}")

    title(8, "Is it there at all? The occlusion score")
    for s in (4, -3):
        print(f"   score {s:2d}: certainty {sigmoid(s):.2f}, " + ("draw the mask" if s > 0 else "the thing is hidden, no mask"))

    title(9, "The presence score: first, is there a forklift at all? Then, is it this box?")
    for there in (.95, .05):
        print(f"   there is one: {there:.2f} x this box: 0.90 = {there * .9:.3f}")

    title(10, "Multiplexing: up to 16 things in one pass")
    for things in (40, 50):
        print(f"   {things} things: alone {things} passes, together {things} / 16 = {things / 16:.2f}, so {int(np.ceil(things / 16))} passes")
