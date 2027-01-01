"""Every small number that Video 51 calculates by hand. Needs only NumPy."""
import numpy as np


def title(s):
    print("\n" + s + "\n" + "-" * len(s))


title("One degree: how far is the hand off?")
for deg, far in ((1, .6), (2, .9)):
    print(f"the camera is turned by {deg} degrees, the thing is {far * 100:.0f} cm away: {np.tan(np.radians(deg)) * far * 100:.1f} cm")

title("Hand-eye calibration: A X = X B, with simple numbers")
def turn(a):
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
def shift(x, y, z):
    M = np.eye(4)
    M[:3, 3] = x, y, z
    return M
X = shift(.065, 0, .035) @ turn(90)                    # from the hand to the camera
A = shift(.1, 0, .05) @ turn(30)                       # how the hand has moved
B = np.linalg.inv(X) @ A @ X                           # how the camera has moved
print("first A, then X:", (A @ X)[:3, 3].round(3))
print("first X, then B:", (X @ B)[:3, 3].round(3), " the same place")

title("GraspNet: one layer, and how many grasps?")
print(f"from 256 numbers to 302: 256 x 302 + 302 = {256 * 302 + 302:,} weights")
print(f"12 turns x 4 depths for 1,024 points: {12 * 4 * 1024:,} grasps, and every one gets a score")

title("How hard do I have to hold? force = weight / (2 x friction)")
for name, newtons, mu in (("our cup, 200 grams", 2, .5), ("think for yourself, 400 grams", 4, .5)):
    print(f"{name}: {newtons} / (2 x {mu}) = {newtons / (2 * mu):.0f} newtons for each finger")

title("Visual servoing: speed = number x error x distance / focal length")
e, z, f = 60, 30, 600
print(f"{e} pixels x {z} cm / {f} = {e * z / f:.0f} cm. With a two in front: {2 * e * z / f:.0f} cm per second")
x, way = 54., [54.]
for _ in range(5):
    x *= .6                                            # every look takes away 40 % of what is left
    way.append(x)
print("an error of 54 mm, and 40 % less with every look:", [round(v) for v in way])

title("How close may a human come? (speed and separation, ISO 10218-2:2025)")
walk, look, stop = 1.6, .1, .3                         # metres per second, seconds to notice, seconds to stop
arm = 1.0                                              # metres per second
parts = {"the human walks": walk * (look + stop), "the arm goes on until it notices": arm * look, "the arm brakes": .15, "the camera could be wrong": .10}
for k, v in parts.items():
    print(f"{k:34s} {v * 100:3.0f} cm")
print(f"{'together':34s} {sum(parts.values()) * 100:3.0f} cm")

title("Question 2: the right thing, and a good grasp")
print(f"0.9 x 0.8 = {.9 * .8:.2f}")
