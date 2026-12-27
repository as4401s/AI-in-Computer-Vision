"""How long does one photo take? Grounding DINO reads the words again for every photo. YOLO-World reads them only once.

What it needs:   the packages of open_tools.py. Close other programs before you measure
What to expect:  the time for the words and the time for a photo, the middle of seven runs on a normal processor
"""
import statistics
import time
import cv2
from open_tools import DATA, GroundingDINO, OWL, YOLOWorld


def seconds(work, runs=7):
    """Run a piece of work a few times, and take the time in the middle."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        work()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


if __name__ == "__main__":
    photo, phrases = cv2.imread(str(DATA / "pears.jpg")), ["an apple", "a green pear"]
    for kind in (GroundingDINO, OWL, YOLOWorld):
        detector = kind()
        detector(photo, phrases)                                           # the first call is slower, so we don't measure it
        print(f"{kind.name:15s} {seconds(lambda: detector(photo, phrases)):.2f} seconds for a photo")
    print(f"{kind.name:15s} {seconds(lambda: detector.model.set_classes(phrases)):.2f} seconds to read the words, only once")
