"""worked_examples.py : every small number that the video calculates by hand.

What it needs:   numpy
"""
import numpy as np

print("1. A weight of zero can learn")
helper, weight, wanted, rate = 2.0, 0.0, 1.0, 0.1
out = helper * weight
mistake = out - wanted
slope = 2 * mistake * helper                            # the slope of (helper * weight - wanted) ** 2, seen from the weight
print(f"   the output is {out:.0f}, the mistake is {mistake:.0f}, and the slope is 2 x {mistake:.0f} x {helper:.0f} = {slope:.0f}")
weight -= rate * slope
print(f"   after one step the weight is {weight:.1f}, and the output is {helper * weight:.1f}")

print("2. The copy has to wait for one step")
for w in (0.0, 0.4):
    print(f"   with the weight {w:.1f}, the copy gets the slope 2 x (output - wanted) x weight = {2 * (helper * w - wanted) * w + 0:.2f}")

print("3. Pause and try: the helper says 1, and we want 2")
slope = 2 * (0 - 2) * 1
print(f"   the slope is {slope}, so the weight becomes {0 - rate * slope:.1f}")

print("4. Cross-attention: the picture asks, three words answer")
fits, says = np.array([.7, .2, .1]), np.array([.5, .2, .1])     # mug, red, table
print(f"   {' + '.join(f'{a} x {b}' for a, b in zip(fits, says))} = {(fits * says).sum():.2f}")

print("5. Decoupled cross-attention: the text, plus the example picture")
print(f"   0.4 + 0.5 x 0.3 = {.4 + .5 * .3:.2f}")

print("6. Pause and try")
print(f"   0.2 + 0.5 x 0.6 = {.2 + .5 * .6:.1f}")

print("7. How well does the picture fit to the drawing? The overlap, divided by everything together")
drawing, painted, both = 100, 95, 90                       # pixels
print(f"   {both} / ({drawing} + {painted} - {both}) = {both / (drawing + painted - both):.2f}")
