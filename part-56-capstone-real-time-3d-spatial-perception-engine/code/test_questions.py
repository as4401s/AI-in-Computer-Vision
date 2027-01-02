"""test_questions.py : is our system any good? 26 questions about three tables, first with one photo, and then with the map.

What it needs:   everything that answer.py needs, and the folder data
What to expect:  some minutes, one line for every question, and the number of right answers

  python test_questions.py map
  python test_questions.py photo
"""
import json
import re
import sys
from pathlib import Path

from answer import Map, answer, ask

DATA = Path(__file__).resolve().parent.parent / "data"
PHOTO = {"table1": "024.jpg", "table2": "020.jpg", "table3": "020.jpg"}        # one good photo of every table


def right(truth, said):
    """A distance may be 3 cm or 20 percent wrong. A name needs its most important word. And yes is yes."""
    said = said.lower()
    if isinstance(truth, (int, float)):
        number = re.search(r"(\d+(?:\.\d+)?)\s*(?:cm|centi)", said) or re.search(r"(\d+(?:\.\d+)?)", said)
        return bool(number) and abs(float(number[1]) - truth) <= max(3, .2 * truth)
    if truth in ("yes", "no"):
        return said.startswith(truth)
    words = truth.split()
    if words[-1] == "box":
        return words[0] in said and "box" in said
    return words[-1] in said


if __name__ == "__main__":
    how, worlds, good, count = sys.argv[1], {}, 0, 0
    for q in json.load(open(DATA / "questions.json")):
        if how == "map":
            world = worlds.setdefault(q["table"], Map(DATA / q["table"]))
            said, _ = answer(world, q["q"], tell=lambda line: None)
        else:
            from PIL import Image
            hint = " Answer with yes or no first." if q["a"] in ("yes", "no") else " Answer with the name of one thing." if isinstance(q["a"], str) else " Answer with one number in centimetres."
            said = ask("The photo shows a table in a warehouse. " + q["q"] + hint, Image.open(DATA / q["table"] / PHOTO[q["table"]]).convert("RGB"), 40)
        ok = right(q["a"], said)
        good, count = good + ok, count + 1
        print(f"{'right' if ok else 'WRONG':6s} truth: {q['a']}   answer: {said}", flush=True)
    print(f"{good} of {count} are right")
