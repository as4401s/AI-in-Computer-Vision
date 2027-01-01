"""Every small number of Video 50, calculated step by step.

How to run it:   python worked_examples.py
What you need:   only Python with NumPy
What you should see: the same numbers as in the video. The expected output is in the README of this folder.
"""
import numpy as np


def title(text):
    """Prints a headline."""
    print("\n" + text + "\n" + "-" * len(text))


title("1. How far away is this car? One camera, one known height")
focal_length, car_height = 1000, 1.5                  # pixels, metres


def distance_from_height(pixels):
    """The smaller the car in the picture, the further away it is."""
    return car_height * focal_length / pixels


for pixels in (50, 25, 15, 14):
    print(f"{pixels} pixels high: {car_height} * {focal_length} / {pixels} = {distance_from_height(pixels):.0f} m")
print(f"one pixel too few, and we are wrong by {distance_from_height(14) - distance_from_height(15):.0f} m")
for metres in (10, 30, 60, 100):
    one_pixel = metres ** 2 / (car_height * focal_length)          # the mistake grows with the square of the distance
    print(f"  at {metres} m, one pixel means about {one_pixel:.1f} m")

title("2. How far away is this car? One flash of laser light")
light = 0.3                                           # metres in one nanosecond
time = 200                                            # nanoseconds, there and back
print(f"{time} ns * {light} m = {time * light:.0f} m there and back, so the car is {time * light / 2:.0f} m away")

title("3. The parking sensor: sound is slow")
print(f"1 m and back: 2 m / 343 m per second = {2 / 343 * 1000:.1f} milliseconds")

title("4. Three eyes that fail for different reasons")
miss = 0.1                                            # each of them misses one car in ten
print(f"{miss} * {miss} * {miss} = {miss ** 3:.3f}, one in {1 / miss ** 3:.0f}")
print("this is only true if they fail independently. Three cameras in the same fog are blind together")

title("5. From the picture to the road: where do the tyres touch the ground?")
focal, height, below = 2000, 2, 200                   # pixels, metres, pixels below the horizon
print(f"{focal} * {height} / {below} = {focal * height / below:.0f} m")

title("6. How fast is car number seven?")
print(f"1 m in 0.1 s = {1 / 0.1:.0f} m/s = {1 / 0.1 * 3.6:.0f} km/h")

title("7. How many fields and cubes?")
print(f"the map from above:  200 * 200 = {200 * 200:,} fields of half a metre")
print(f"the cubes:      200 * 200 * 16 = {200 * 200 * 16:,} cubes of 40 centimetres")

title("8. Six places on the road, six ways to use the pedals")
print(f"6 * 6 = {6 * 6} ways")

title("9. A child runs towards our lane. Can we drive on?")
child_speed, gap, lane, we_arrive = 3.0, 6.0, 3.5, 2.5
enters, leaves = gap / child_speed, (gap + lane) / child_speed
print(f"the child enters our lane after {enters:.1f} s and leaves it after {leaves:.1f} s")
print(f"we arrive after {we_arrive} s:", "brake!" if enters < we_arrive < leaves else "drive on")

title("10. How many miles without an accident prove that a car is safe?")
human = 1.09e-8                                       # deaths per mile in the United States, 2013
miles = -np.log(0.05) / human                         # 95 % sure
print(f"{-np.log(0.05):.2f} / {human} = {miles / 1e6:.0f} million miles without a single death")
years = miles / (100 * 25 * 24 * 365)                 # 100 cars, 25 miles per hour, day and night
print(f"100 cars, day and night, at 25 miles per hour: {years:.1f} years")
print(f"after 100 million miles without a death, the truth could still be 1 in {100 / -np.log(0.05):.0f} million miles")

title("11. The two ways in question 3")
brake, around = {"braking": 5, "being slow": 2}, {"being close": 15, "leaving the middle": 1}
for name, cost in (("it brakes", brake), ("it goes around", around)):
    print(f"{name}:", " + ".join(map(str, cost.values())), "=", sum(cost.values()))
print("the cheapest way wins:", "brake" if sum(brake.values()) < sum(around.values()) else "go around")
