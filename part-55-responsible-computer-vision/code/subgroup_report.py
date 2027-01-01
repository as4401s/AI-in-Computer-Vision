"""
The average isn't enough: a report for every group   (Video 55)

What it does:  reads the answers of a small network that looks for an enlarged heart on X-rays (one line per picture: sex, age, view,
               truth, answer). First, it looks for a limit on other pictures: at most 15 % false alarms. Then it counts, for every group:
               how many enlarged hearts are found, and how many healthy people get a false alarm. And how sure can we be of these numbers?
What it needs: pandas, numpy, and answers.csv in the folder data (made by train_hearts.py out of X-rays of the NIH Clinical Center).
Run:           python subgroup_report.py
What you see:  one line per group. The numbers in brackets: if we had other patients of the same kind, it would mostly be between them.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FALSE_ALARMS = .15


def groups(t):
    """Name of the group, and who belongs to it (True or False for every line)."""
    return {"everybody": t["truth"] >= 0,
            "women": t["sex"] == "F", "men": t["sex"] == "M",
            "under 40": t["age"] < 40, "40 to 59": t["age"].between(40, 59), "60 and older": t["age"] >= 60,
            "standing": t["view"] == "PA", "in bed": t["view"] == "AP"}


def between(hits, rng=np.random.default_rng(0)):
    """Draw the same number of patients 1,000 times out of this group: where are 95 of 100 results?"""
    draws = rng.choice(hits, (1000, len(hits))).mean(1)
    return np.percentile(draws, [2.5, 97.5])


def report(t, limit):
    rows = []
    for name, who in groups(t).items():
        g = t[who]
        found = g.loc[g["truth"] == 1, "answer"].values > limit
        alarm = g.loc[g["truth"] == 0, "answer"].values > limit
        rows.append((name, len(g), found.mean(), *between(found), alarm.mean(), *between(alarm)))
    return pd.DataFrame(rows, columns=["group", "pictures", "found", "f0", "f1", "false alarm", "a0", "a1"])


def main(file):
    t = pd.read_csv(file)
    other, test = t[t["part"] == "limit"], t[t["part"] == "test"]
    limit = other.loc[other["truth"] == 0, "answer"].quantile(1 - FALSE_ALARMS)        # chosen on other patients, and not on the test
    print(f"the limit: {limit:.2f}\n")
    print("group          pictures    enlarged hearts found    false alarms")
    for r in report(test, limit).itertuples(index=False):
        print(f"{r[0]:14s}{r[1]:9d}{r[2]:12.0%}  ({r[3]:.0%} to {r[4]:.0%}){r[5]:12.0%}  ({r[6]:.0%} to {r[7]:.0%})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "data", "answers.csv"))
