"""Ask for anything in plain words, and get a box drawn around it.

What it needs:   the packages of open_tools.py, and in the first run the internet (the networks have 30 to 690 MB)
What to expect:  the answers of three detectors, and data/results/ask_*.jpg
                 python ask.py                                              our photo of apples and pears
                 python ask.py my_photo.jpg "a blue mug" "a wooden spoon"   your photo and your words
"""
import sys
import time
import cv2
from open_tools import DATA, GroundingDINO, OWL, YOLOWorld, draw

if __name__ == "__main__":
    file = sys.argv[1] if len(sys.argv) > 1 else str(DATA / "pears.jpg")
    phrases = sys.argv[2:] or ["an apple", "a green pear"]
    photo = cv2.imread(file)
    for kind in (GroundingDINO, OWL, YOLOWorld):
        detector = kind()
        detector(photo, phrases)                                           # the first call is slower, so we don't measure it
        start = time.time()
        answers = detector(photo, phrases)
        print(f"{kind.name}: {len(answers)} answers in {time.time() - start:.2f} seconds")
        for *box, s, n in sorted(answers, key=lambda q: -q[4]):
            print(f"   {phrases[n]:28s} {s:.2f}   box " + " ".join(f"{v:5.0f}" for v in box))
        draw(photo, answers, phrases, DATA / f"results/ask_{kind.__name__}.jpg")
