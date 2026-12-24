"""Squeeze the same video with seven strengths, and measure what is left.

What it does : saves the dog video with the H.264 setting CRF from 18 (good) to 51 (very strong), and
               compares every frame with the original by PSNR and SSIM
What it needs: the free tool FFmpeg (with libx264)
What to expect: the file goes from 4.2 million to 0.1 million bytes, and the PSNR from 49 to 28 dB
Run          : python code/seven_strengths.py
"""
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
name = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "data" / "dog_original.mp4")

print("crf      bytes   PSNR     SSIM")
for crf in [18, 23, 28, 34, 40, 46, 51]:
    out = str(HERE.parent / "data" / f"dog_{crf}.mp4")
    # one I-frame in every second (-g 30), constant quality (-crf)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", name, "-an", "-c:v", "libx264",
                    "-crf", str(crf), "-g", "30", "-keyint_min", "30", "-sc_threshold", "0", out], check=True)
    # compare the squeezed video with the original, frame by frame
    test = subprocess.run(["ffmpeg", "-i", out, "-i", name, "-lavfi",
                           "[0:v][1:v]psnr;[0:v][1:v]ssim", "-f", "null", "-"], capture_output=True, text=True).stderr
    psnr = float(re.search(r"PSNR.*average:([\d.]+)", test).group(1))
    ssim = float(re.search(r"SSIM.*All:([\d.]+)", test).group(1))
    print(f"{crf:3d} {os.path.getsize(out):10,}   {psnr:4.1f} dB  {ssim:.3f}")
    os.remove(out)
