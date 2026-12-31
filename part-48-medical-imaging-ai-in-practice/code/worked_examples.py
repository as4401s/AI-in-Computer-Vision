"""Every small number that video 48 calculates by hand.

How to run it:   python worked_examples.py
What it needs:   numpy
What you should see: the output in the README of this folder.
"""
import numpy as np


def head(text):
    print("\n" + text + "\n" + "-" * len(text))


head("How big is one CT scan?")
slice_mb = 512 * 512 * 2 / 1024 / 1024              # 512 x 512 pixels, 2 bytes for each of them
print(f"one slice: 512 x 512 x 2 bytes = {slice_mb} megabytes")
print(f"300 slices: 300 x {slice_mb} = {300 * slice_mb:.0f} megabytes")

head("The heart ratio")
heart, chest = 15, 30                               # centimetres
print(f"{heart} cm / {chest} cm = {heart / chest}   (above 0.5 means: too big)")

head("The night list")
minutes = 5                                         # for every picture
place = 28                                          # the urgent patient
print(f"number {place} waits for {place - 1} x {minutes} = {(place - 1) * minutes} minutes")
print(f"pause and try: 12 pictures per hour, number 37 waits for 36 / 12 = {36 / 12:.0f} hours")
print(f"question 1: from place 31 to place 1, 10 pictures per hour: 30 / 10 = {30 / 10:.0f} hours")

head("Eleven minutes, for the brain")
print(f"11 x 1.9 million = {11 * 1.9:.1f} million nerve cells")

head("When a disease is rare")
people, sick = 1000, 10
finds, right_for_healthy = 0.90, 0.90
true_alarms = finds * sick
false_alarms = (1 - right_for_healthy) * (people - sick)
print(f"of {sick} sick people, it finds {true_alarms:.0f}")
print(f"of {people - sick} healthy people, {false_alarms:.0f} get a false alarm")
print(f"right alarms: {true_alarms:.0f} / {true_alarms + false_alarms:.0f} = {true_alarms / (true_alarms + false_alarms):.1%}")
print(f"question 2: 10 of 40 alarms are real: {10 / 40:.0%}")

head("Federated learning: the average of two hospitals")
patients = np.array([300, 100])
numbers = np.array([2.0, 6.0])                      # the same weight of the model, trained in two places
print(f"(300 x 2 + 100 x 6) / 400 = {(patients * numbers).sum() / patients.sum()}")
print(f"without the patients, it would be {numbers.mean()}")

head("AUC by hand: how often does the sick one get the higher number?")
sick_scores, healthy_scores = np.array([0.9, 0.6]), np.array([0.7, 0.3, 0.2])
pairs = sick_scores[:, None] > healthy_scores[None]
print(f"{pairs.sum()} of {pairs.size} pairs are right: AUC = {pairs.mean():.2f}")
