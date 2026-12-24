"""How big is a video without compression, and which kinds of frames are inside the file?

What it does : opens a video with OpenCV, calculates its size if we kept every number, compares this
               with the size of the file, and then lists the type and the size of every frame
What it needs: opencv-python, and the free tool FFmpeg (it brings ffprobe)
What to expect: the file is 246 times smaller than the raw numbers; one big I-frame, then small ones
Run          : python code/raw_size_and_frame_types.py
               python code/raw_size_and_frame_types.py my_video.mp4
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
name = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "data" / "dog.mp4")

# --- 1. The raw size: width x height x bytes per pixel x number of frames -----------------------
video = cv2.VideoCapture(name)
w = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
raw = w * h * 1.5 * n                      # 1.5 bytes per pixel: colours stored as 4:2:0, 8 bits
file = os.path.getsize(name)
print(f"{w} x {h} pixels, {n} frames")
print(f"raw : {raw:,.0f} bytes")
print(f"file: {file:,} bytes, {raw / file:.0f} times smaller")

# --- 2. The bitrate, and how many bits one pixel gets --------------------------------------------
seconds = n / video.get(cv2.CAP_PROP_FPS)
print(f"bitrate: {file * 8 / seconds / 1e6:.2f} million bits per second")
print(f"one pixel: {file * 8 / (w * h * n):.3f} bits (12 bits before)")


# --- 3. The frames in the file: I, P and B --------------------------------------------------------
def frames(path):
    """Ask ffprobe for the type (I, P or B) and the size in bytes of every frame."""
    ask = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "frame=pict_type,pkt_size", "-of", "json", path]
    answer = json.loads(subprocess.run(ask, capture_output=True, text=True, check=True).stdout)
    return [(f["pict_type"], int(f["pkt_size"])) for f in answer["frames"]]


# Save the original clip with one I-frame in every second (30 frames), like in the lesson.
original = name if len(sys.argv) > 1 else str(HERE.parent / "data" / "dog_original.mp4")
again = str(HERE.parent / "data" / "every_second.mp4")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", original, "-c:v", "libx264", "-crf", "23",
                "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", "-an", again], check=True)
found = frames(again)
total = sum(size for _, size in found)
print("\nthe first frames:", " ".join(f"{t}:{s:,}" for t, s in found[:8]))
for kind in "IPB":
    sizes = [size for t, size in found if t == kind]
    if sizes:
        print(f"{kind}-frames: {len(sizes):3d}, {sum(sizes) / len(sizes):9,.0f} bytes on average, "
              f"{100 * sum(sizes) / total:4.1f} % of the file")
