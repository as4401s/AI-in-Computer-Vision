"""The small numbers of video 27, calculated again. Needs only NumPy.

What to expect: nine short examples. Every number is the same as in the video.
"""
import numpy as np

print("1. From the picture into the room: a pixel, a depth, and the focal length f = 500")
f = 500
for depth in (2., 1.8, 2.2):
    print(f"   100 pixels right of the middle, {depth:.1f} m away: 100 * {depth:.1f} / {f} = {100 * depth / f:.2f} m to the right")

print("\n2. The depth jumps, so the point jumps")
print(f"   the point stands still at 2 m, but the network says 1.8 and 2.2: the point jumps {2.2 - 1.8:.1f} m back and forth")

print("\n3. Scene flow: an arrow in 3D, with a length in metres")
before, after = np.array([1., 0, 5]), np.array([1.3, 0, 4.6])
flow = after - before
print(f"   from {before} to {after}: {flow[0]:.1f} m to the right, {-flow[2]:.1f} m nearer   length {np.linalg.norm(flow):.1f} m")

print("\n4. The camera moves, and the object moves too")
camera, seen = 0.5, -0.2
print(f"   the camera steps {camera} m to the right, so everything that stands still moves {-camera} m")
print(f"   our point moves {seen} m: its own movement is {seen} - ({-camera}) = {seen + camera:.1f} m to the right")

print("\n5. Repair a depth with a scale and a shift: true = a * network + b")
network, true = np.array([.25, .75]), np.array([2., 4.])
a, b = np.polyfit(network, true, 1)
print(f"   the network says {network}, the truth is {true}: a = {a:.0f}, b = {b:.0f}")
print(f"   now a third point: the network says 0.50, so it is {a * .5 + b:.0f} m away")

print("\n6. As rigid as possible: do two points keep their distance?")
A, B = np.array([0., 0]), np.array([3., 4])
good, bad = (np.array([1., 0]), np.array([4., 4])), (np.array([1., 0]), np.array([7., 8]))
start = np.linalg.norm(A - B)
print(f"   at the start: A {A}, B {B}   distance {start:.0f}")
for name, (a2, b2) in (("track 1", good), ("track 2", bad)):
    d = np.linalg.norm(a2 - b2)
    print(f"   {name}: A {a2}, B {b2}   distance {d:.0f}   penalty |{d:.0f} - {start:.0f}| = {abs(d - start):.0f}")

print("\n7. The penalty counts only for points that belong together (weight s)")
for name, s in (("two points on the same box", 1.), ("a point on the box, a point on the floor", 0.)):
    print(f"   {name}: s = {s:.0f}, so {s:.0f} * 5 = {s * 5:.0f}")

print("\n8. Pause and try: 50 pixels right of the middle, 4 m away, f = 500")
print(f"   50 * 4 / 500 = {50 * 4 / 500:.1f} m to the right")

print("\n9. Pause and try: the distance was 10 centimetres, now it is 13. The points belong together")
print(f"   1 * |13 - 10| = {abs(13 - 10)}")

print("\n10. Question two: scale 2, shift 1, and the network says 1.5")
print(f"   2 * 1.5 + 1 = {2 * 1.5 + 1:.0f} metres")
