"""Every small number that Video 45 calculates by hand. Needs only NumPy.

How to run it:   python worked_examples.py
"""
import numpy as np


def title(text):
    print("\n" + text + "\n" + "-" * len(text))


def check_digit(number):
    """The digits times 3, 1, 3, 1, ... and then what is missing to the next ten."""
    total = sum(int(d) * (3 if k % 2 == 0 else 1) for k, d in enumerate(number))
    return total, -total % 10


def repairs(read, right):
    """The smallest number of changed, missing and extra letters (Levenshtein distance)."""
    row = list(range(len(right) + 1))
    for i, a in enumerate(read, 1):
        last, row[0] = row[0], i
        for j, b in enumerate(right, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (a != b))
    return row[-1]


title("A chain of four steps, and each one is right 9 times out of 10")
print("after step 1, 2, 3 and 4:", np.round(.9 ** np.arange(1, 5), 2))
print("pause and try, three steps with 0.8:", round(.8 ** 3, 2))
print("question 1, two steps with 0.9:", round(.9 ** 2, 2))

title("A tracking number with twelve digits, and every digit is right 99 times out of 100")
print("all twelve are right:", round(.99 ** 12, 2), "  so about every", round(1 / (1 - .99 ** 12)), "th number is wrong")

title("The character error rate")
n = repairs("4327", "48277")
print("the label says 48277, the computer reads 4327:", n, "repairs /", len("48277"), "digits =", n / 5)

title("The eye of GOT: pixels, patches, tokens")
print("1024 / 16 =", 1024 // 16, "patches in a row. Two layers pack 2 x 2:", 1024 // 16 // 2, "and then", 1024 // 64)
print("tokens for a page:", (1024 // 64) ** 2, "  letters of our page for one token:", round(1843 / 256, 1))
print("pause and try, 640 x 640 pixels:", (640 // 64) ** 2, "tokens")

title("MaxSim: every word takes its best piece, and then we add")
page1 = np.array([[.2, .9, .1], [.1, .3, .8]])          # rows: man, bag. columns: three pieces of the page
page2 = np.array([[.3, .9, .2], [.1, .2, .2]])
for name, table in (("page 1", page1), ("page 2", page2), ("pause and try", np.array([[.6, .2], [.4, .7]]))):
    print(f"{name:14s} best pieces {table.max(1)}   sum {table.max(1).sum():.1f}")
print("question 2:", round(sum([.9, .5, .6]), 1))

title("What does the index cost? (ColPali)")
one = 1030 * 128 * 2
print("1,030 vectors x 128 numbers x 2 bytes =", one, "bytes for a page, and", round(one * 1e6 / 1e9), "GB for a million pages")

title("A digit that checks")
for number, last in (("4827", 7), ("1609", 2), ("1009", 2), ("12", None)):
    total, digit = check_digit(number)
    print(f"{number}: sum {total}, so the last digit is {digit}", "" if last is None else "- it fits" if last == digit else f"- but it is {last}: something is wrong")

title("The dose report: do the four numbers fit to the total?")
print("4.2 + 152.6 + 268.1 + 407.4 =", round(4.2 + 152.6 + 268.1 + 407.4, 1), "  and with a lost dot:", round(4.2 + 1526 + 268.1 + 407.4, 1))
