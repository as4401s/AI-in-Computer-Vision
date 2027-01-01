"""
Does the small model pick the right tool? Twenty questions   (Video 53)

What it does:  shows the model the same menu of tools that our agent uses, asks twenty questions, and checks the tool that it picks.
               No photo is needed for this test, only the question.
What it needs: everything that tools.py needs.
Run:           python menu_test.py
What you see:  every question with the picked tool, and at the end how many are right. About ten minutes without a graphics card.
"""
import re

import agent as A
import tools as T

QUESTIONS = [
    ("How many parcels are on this shelf?", "count"), ("Which place has parcel 9941 0957?", "read"), ("How far away is the red box?", "measure"),
    ("What is in the dark corner at the bottom?", "light"), ("How many donuts are on the tray?", "count"), ("What is the serial number on this machine?", "read"),
    ("Can the robot reach the cup? Its arm is 80 centimetres long.", "measure"), ("Is there something in the shadow under the table?", "light"),
    ("Who is the parcel at B3 for?", "read"), ("Are there more than ten bottles in the crate?", "count"), ("Which bottle is closer to the camera?", "measure"),
    ("What is written on the small sign?", "read"), ("How many red blood cells do you see?", "count"), ("How wide is the gap between the two boxes?", "measure"),
    ("It is too dark here. Is the door open?", "light"), ("Is the fork or the plate nearer to us?", "measure"), ("What does the expiry date on the milk say?", "read"),
    ("Count the birds over the beach.", "count"), ("What hides in the black part of this picture?", "light"), ("What is the weight on the label of parcel 4104 9617?", "read")]


def main():
    good = 0
    for question, wanted in QUESTIONS:
        answer = T.ask(f"{A.MENU}Question: {question}\nNotes so far: nothing yet", longest=40)
        tool = (re.findall(r'"tool"\s*:\s*"(\w+)', answer) or ["nothing"])[0]
        good += tool == wanted
        print(f"{'right' if tool == wanted else 'WRONG':6s}{tool:8s} {question}", flush=True)
    print(f"{good} of {len(QUESTIONS)} are right")


if __name__ == "__main__":
    main()
