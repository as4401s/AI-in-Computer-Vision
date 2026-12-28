"""Every small number that the video calculates by hand. Needs only numpy.

Try it:          python worked_examples.py
"""
import numpy as np

print("1. Drift: every step is wrong by 1 centimetre, always to the same side")
for n in (10, 100, 500):
    print(f"   after {n} steps: {n * .01:.1f} metres wrong")

print("\n2. Direct: the pixel was 100, now it is 130. One pixel further to the right, it gets darker by 10")
print(f"   (130 - 100) / 10 = {(130 - 100) // 10} pixels to the right")

print("\n3. Close the loop: four streets, and at the end, we should stand at the start again")
steps = np.array([[10, 0], [0, 10], [-10, 0], [0, -8.]])
end = steps.sum(0)
print(f"   our map says: {end}, so it is wrong by {np.linalg.norm(end):.0f} metres")
fixed = steps - end / len(steps)
print(f"   every street takes one quarter of it: {np.linalg.norm(end) / 4} metres; now we end at {fixed.sum(0)}")

print("\n4. Scale drift: every room looks 5 percent larger than the one before")
print(f"   after 5 rooms: 1.05 x 1.05 x 1.05 x 1.05 x 1.05 = {1.05 ** 5:.2f}")

print("\n5. An IMU that measures 0.1 metres per second squared too much")
for t in (1, 10, 20):
    print(f"   after {t} seconds: 0.5 x 0.1 x {t} x {t} = {.5 * .1 * t * t:.2f} metres wrong")

print("\n6. ATE: four places are wrong by 1, 1, 3 and 5 centimetres")
e = np.array([1, 1, 3, 5])
print(f"   squares {e ** 2}, together {np.sum(e ** 2)}, divided by 4 = {np.mean(e ** 2):.0f}, and the root is {np.sqrt(np.mean(e ** 2)):.0f}")

print("\n7. RPE: we walk 100 cm in one second, but our map says 102 cm")
print(f"   {102 - 100} centimetres wrong in one second")

print("\n8. Pause and try, one: a drone flies five equal parts in a circle, and the map says it ends 10 metres away from the start")
print(f"   10 / 5 = {10 / 5:.0f} metres for every part")
print("\n9. Pause and try, two: two places are wrong by 1 and 7 centimetres")
e = np.array([1, 7])
print(f"   1 + 49 = {np.sum(e ** 2)}, divided by 2 = {np.mean(e ** 2):.0f}, and the root is {np.sqrt(np.mean(e ** 2)):.0f}")
