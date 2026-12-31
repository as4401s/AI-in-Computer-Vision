"""Does our colleague still work as on the first day? A chart with an alarm.

Every day, we count how many patients the model marks. After day 60, the X-ray machine gets a new software, and the
pictures look sharper (we have simulated that with a sharpening filter). The answers of the model are real.

How to run it:   python monitor.py
What you should see: the average and the limit, and the day of the first alarm.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "data", "marked_per_day.json")) as f:
    marked = np.array(json.load(f)["percent"])      # 120 days: percent of the patients that the model has marked
alarms = []


def call_somebody(day):
    """In a hospital, that would be a phone call. Here, we only write it down."""
    alarms.append(day + 1)


start = marked[:30]
limit = start.mean() + 3 * start.std()
for day, today in enumerate(marked):
    if today > limit: call_somebody(day)

print(f"the first 30 days: {start.mean():.1f} percent, and the spread is {start.std():.1f}")
print(f"the limit: {start.mean():.1f} + 3 x {start.std():.1f} = {limit:.1f} percent")
print(f"day 1 to 60: {marked[:60].mean():.1f} percent. Day 61 to 120: {marked[60:].mean():.1f} percent")
print(f"{len(alarms)} alarms, the first one on day {alarms[0]}")
