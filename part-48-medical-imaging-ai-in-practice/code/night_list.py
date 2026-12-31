"""The night list: who waits how long, with and without our colleague?

Forty X-rays wait, and one of them shows air around the lung. That patient is urgent. The doctor needs 5 minutes for
every picture. Our colleague looks at all of them first, and the marked ones go to the top of the list, the highest
score first. The scores are real answers of our model for patients it has never seen.

How to run it:   python night_list.py
What you should see: the waiting time without and with the colleague, for the patients that it finds, and for the others.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NIGHTS, PICTURES, MINUTES = 1000, 40, 5

with open(os.path.join(HERE, "..", "data", "air_scores.json")) as f:
    saved = json.load(f)
scores, air = np.array(saved["score"]), np.array(saved["air"], bool)
limit = saved["limit"]                              # above this number, the colleague says: please look now
rng = np.random.default_rng(1)


def one_night():
    """Draws 40 patients. Gives back the waiting time of the urgent one without and with the colleague, and if it was found."""
    who = np.append(rng.choice(np.where(~air)[0], PICTURES - 1, replace=False), rng.choice(np.where(air)[0]))
    rng.shuffle(who)
    urgent = np.where(air[who])[0][0]                # the place of the urgent patient in the list
    marked = np.where(scores[who] > limit)[0]
    marked = marked[np.argsort(-scores[who][marked])]
    new_list = list(marked) + [i for i in range(PICTURES) if i not in marked]
    return urgent * MINUTES, new_list.index(urgent) * MINUTES, urgent in marked


nights = [one_night() for _ in range(NIGHTS)]
before, after, found = (np.array(x) for x in zip(*nights))
print(f"it finds {(scores[air] > limit).mean():.0%} of the patients with air, and marks {(scores[~air] > limit).mean():.0%} of the others")
print(f"{NIGHTS} nights, an urgent patient waits {before.mean():.0f} minutes without the colleague, and {after.mean():.0f} with it")
print(f"found ({found.mean():.0%} of the nights): {before[found].mean():.0f} -> {after[found].mean():.0f} minutes")
print(f"missed ({(~found).mean():.0%} of the nights): {before[~found].mean():.0f} -> {after[~found].mean():.0f} minutes")
hour = np.minimum(after, 60)                         # a simple rule: nobody waits for more than one hour
print(f"with the rule of one hour, the missed ones wait {hour[~found].mean():.0f} minutes")
