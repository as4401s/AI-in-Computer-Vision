"""Every small number of Video 49, calculated step by step.

How to run it:   python worked_examples.py
What you need:   only Python with NumPy
What you should see: the same numbers as in the video. The expected output is in the README of this folder.
"""
import numpy as np


def title(text):
    """Prints a headline."""
    print("\n" + text + "\n" + "-" * len(text))


title("1. How many parcels pass in one second?")
speed, distance = 2.5, 1.25                          # metres per second, metres from parcel to parcel
throughput = speed / distance
print(f"{speed} / {distance} = {throughput:.0f} parcels per second, {throughput * 3600:,.0f} per hour")
print(f"for 50,000 parcels per hour we need {np.ceil(50000 / (throughput * 3600)):.0f} belts")
print(f"23.1 billion parcels per year are {23.1e9 / (365 * 24 * 3600):.0f} in every second")

title("2. How much time does the computer have?")
print(f"10 m / {speed} m per second = {10 / speed:.0f} seconds")

title("3. One letter in a Code 128 barcode is 11 steps wide")
letter_w = [3, 1, 1, 3, 2, 1]                         # bar, gap, bar, gap, bar, gap of the letter W
print("the W:", " + ".join(map(str, letter_w)), "=", sum(letter_w))


def check_digit(digits):
    """The last digit of a product barcode (GS1): times 3, 1, 3, 1 ... from the right, and then up to the next ten."""
    weights = [3 if i % 2 == 0 else 1 for i in range(len(digits))][::-1]
    parts = [d * w for d, w in zip(digits, weights)]
    return parts, sum(parts), (10 - sum(parts) % 10) % 10


title("4. The check digit")
for name, digits in (("right", [4, 7, 1, 2]), ("one digit is read wrong", [4, 1, 1, 2])):
    parts, total, last = check_digit(digits)
    print(f"{name}: {digits} -> {' + '.join(map(str, parts))} = {total}, check digit {last}")

title("5. Blur: the speed times the time")
for seconds in (1 / 1000, 1 / 10000):
    print(f"{speed * 1000:.0f} mm per second * {seconds:.4f} s = {speed * 1000 * seconds:.2f} mm")
print("the thinnest bar is 0.5 mm wide, so 2.5 mm are", int(2.5 / 0.5), "bars")

title("6. Ninety-nine percent of a million")
print(f"{1_000_000 * 0.01:,.0f} parcels need help. And one tenth of a percent is {1_000_000 * 0.001:,.0f} parcels")

title("7. Measure a box with a depth camera")
belt, top, focal_length, pixels = 200, 170, 600, 120  # centimetres, centimetres, pixels, pixels
print(f"height: {belt} - {top} = {belt - top} cm")
print(f"length: {pixels} * {top} / {focal_length} = {pixels * top / focal_length:.0f} cm")
print(f"with the distance of the belt: {pixels} * {belt} / {focal_length} = {pixels * belt / focal_length:.0f} cm, too long")

title("8. The robot hand")
print(f"3600 s / 6 s = {3600 / 6:.0f} grabs per hour, and nine of ten hold: {3600 / 6 * 0.9:.0f} parcels")

title("9. How far does a forklift still go?")
v, brake = 3.0, 2.0                                  # metres per second, metres per second squared
for notice in (0.2, 1.0):
    print(f"{v} * {notice} + {v}^2 / (2 * {brake}) = {v * notice:.1f} + {v ** 2 / (2 * brake):.2f} = {v * notice + v ** 2 / (2 * brake):.2f} m")

title("10. Zero mistakes in 1,000 parcels")
rate = 0.003
print(f"if 3 of 1,000 went wrong, the chance to see none in 1,000 parcels is {(1 - rate) ** 1000:.0%}. So we can't exclude it")

title("11. The three questions at the end")
print(f"3 / 1.5 = {3 / 1.5:.0f} parcels per second")
print(f"194 / 200 = {194 / 200:.0%} first-pass read rate")
print(f"100 * 150 / 500 = {100 * 150 / 500:.0f} cm")
