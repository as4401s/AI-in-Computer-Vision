"""What does strong compression do to a detector?

What it does : squeezes a film of a parking lot, gives every fourth frame to a real detector (YOLO11),
               and counts in how many frames it finds a person, a bicycle and a car
What it needs: opencv-python, ultralytics, and the free tool FFmpeg
               the first run downloads the network (about 45 MB)
What to expect: the small things disappear first: the bicycle, then the person, and last the car
Run          : python code/detector_and_compression.py        (about 15 minutes without a graphics card)
"""
import os
import subprocess
from pathlib import Path

import cv2
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
name = str(HERE.parent / "data" / "parking_lot.mp4")
network = YOLO("yolo11m-seg.pt")


def count(path):
    """In how many of the tested frames does the network find each thing (score 0.5 or more)?"""
    found = {"person": 0, "bicycle": 0, "car": 0}
    video, i = cv2.VideoCapture(path), 0
    while True:
        ok, frame = video.read()
        if not ok:
            return found
        if i % 4 == 0:
            result = network.predict(frame, conf=0.5, imgsz=768, verbose=False)[0]
            seen = {network.names[int(k)] for k in result.boxes.cls}
            for thing in found:
                found[thing] += thing in seen
        i += 1


size = os.path.getsize(name)
print("original       ", count(name))
for crf in [28, 34, 40, 46]:
    out = str(HERE.parent / "data" / f"lot_{crf}.mp4")
    # -an leaves the sound out, so that we compare only the pictures
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", name, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", str(crf), "-g", "60", out], check=True)
    print(f"{size / os.path.getsize(out):5.0f} x smaller", count(out))
    os.remove(out)
