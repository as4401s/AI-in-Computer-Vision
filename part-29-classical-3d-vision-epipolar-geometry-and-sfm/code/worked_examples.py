"""Every small number that the video calculates by hand. Needs only NumPy.

Try it:          python worked_examples.py
What to expect:  one second
"""
import numpy as np

print("1. A lost hiker and two friends. Anna stands at (0, 0), Ben stands 4 kilometres east of her, at (4, 0)")
anna, ben = np.array([0., 0.]), np.array([4., 0.])
see_a, see_b = np.array([1., 1.]), np.array([-1., 3.])                    # Anna: 1 east, 1 north.  Ben: 1 west, 3 north
s, _ = np.linalg.solve(np.c_[see_a, -see_b], ben - anna)
print(f"   the two lines meet at {anna + s * see_a}: 3 kilometres east and 3 kilometres north of Anna")

print("\n2. One pixel is a line in the room: points at three depths that fall on the same pixel")
for X, Z in ((.2, 1), (.4, 2), (.8, 4)):
    print(f"   {X} metres to the right, {Z} metres away:  {X} / {Z} = {X / Z:.1f}")

print("\n3. The essential matrix by hand: the camera moves one step to the right and does not turn")
t, R = np.array([1., 0, 0]), np.eye(3)
E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R
p = np.array([.2, .5, 1])
print(f"   E =\n{E + 0.}\n   the point {p[:2]} in photo 1 gives the line {E @ p + 0.} in photo 2")
for q in (np.array([-.3, .5, 1]), np.array([-.3, .7, 1])):
    print(f"   {q[:2]} in photo 2: q E p = {q @ E @ p:.1f}   {'on the line: it fits' if abs(q @ E @ p) < 1e-9 else 'not on the line: a wrong pair'}")

print("\n4. The fundamental matrix has 3 x 3 = 9 numbers. The scale does not matter, so 8 pairs of points are enough")

print("\n5. RANSAC: half of the pairs are right, and we take eight by chance")
print(f"   all eight are right in 1 of {2 ** 8} tries.   With five pairs: 1 of {2 ** 5}")
for k in (8, 5):
    print(f"   to be 99 % sure with {k} pairs: {np.log(1 - .99) / np.log(1 - .5 ** k):.0f} tries")

print("\n6. Depth from two photos: the camera moves half a metre to the side, the lens has 500 pixels, the point jumps by 100 pixels")
print(f"   500 x 0.5 / 100 = {500 * .5 / 100} metres away")

print("\n7. The reprojection error: we saw the point at (100, 200), but our 3D point lands at (103, 204)")
print(f"   3 pixels and 4 pixels: {np.hypot(3, 4):.0f} pixels wrong")

print("\n8. How many pairs of photos?")
for n in (10, 100, 206):
    print(f"   {n} photos: {n} x {n - 1} / 2 = {n * (n - 1) // 2} pairs")

print("\n9. Pause and try, one: the lens has 500 pixels, the camera moves 0.5 metres, and the point jumps by 50 pixels")
print(f"   500 x 0.5 / 50 = {500 * .5 / 50:.0f} metres away")
print("\n10. Pause and try, two: 5 photos of a statue, how many pairs?")
print(f"   5 x 4 / 2 = {5 * 4 // 2} pairs")

print("\n11. Question two: 6 pixels to the side and 8 pixels down")
print(f"   {np.hypot(6, 8):.0f} pixels wrong")
