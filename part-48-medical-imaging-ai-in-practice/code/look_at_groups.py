"""Never trust one number for everybody: our colleague, with and without a chest tube.

A tube is the treatment for air around the lung. We have looked at 94 X-rays with air around the lung, one by one, and
written down: is there a tube in the chest, or not? Then we calculate the same numbers for both groups.
The idea comes from Oakden-Rayner and others, "Hidden stratification", 2020.

How to run it:   python look_at_groups.py
What you should see: a very good AUC with a tube, a weak one without, and what that means for the waiting time.
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "..", "data", "air_scores.json")) as f:
    saved = json.load(f)
scores, air, limit = np.array(saved["score"]), np.array(saved["air"], bool), saved["limit"]
healthy = np.where(~air)[0]                          # no air around the lung
groups = {"everybody": np.where(air)[0], "with a tube": np.array(saved["tube"]), "without a tube": np.array(saved["no_tube"])}


def auc(sick):
    """How often does a patient of this group get a higher number than a patient without air?"""
    return (scores[sick][:, None] > scores[healthy][None]).mean()


def waiting(sick, nights=1000, pictures=40, minutes=5):
    """The nights of night_list.py again, but the urgent patient comes from this group."""
    rng, total = np.random.default_rng(1), 0
    for _ in range(nights):
        who = np.append(rng.choice(healthy, pictures - 1, replace=False), rng.choice(sick))
        rng.shuffle(who)
        urgent = np.where(air[who])[0][0]
        marked = np.where(scores[who] > limit)[0]
        marked = marked[np.argsort(-scores[who][marked])]
        new_list = list(marked) + [i for i in range(pictures) if i not in marked]
        total += new_list.index(urgent) * minutes
    return total / nights


for name, sick in groups.items():
    found = (scores[sick] > limit).mean()
    print(f"{name:15s} {len(sick):4d} X-rays with air: AUC {auc(sick):.2f}, it finds {found:.0%}, waiting time {waiting(sick):.0f} minutes")
