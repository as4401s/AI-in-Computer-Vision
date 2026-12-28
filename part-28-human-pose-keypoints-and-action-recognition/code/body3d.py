"""From a flat stick figure to 3D: MediaPipe Pose guesses the depth of every joint.

What it needs:   mediapipe (Apache 2.0), opencv-python; the model is fetched once (30 MB)
What to expect:  33 points in metres, with the middle of the hips at 0, 0, 0 (data/results/NAME_3d.npz).
                 Then the same dancer can be drawn from the side, although no camera was there. The depth is a guess
Try it:          python body3d.py dancer
"""
import pathlib
import sys

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from clips import fetch, frames
from pose import JOBS

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
MODEL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
ARMS = {"left upper arm": (11, 13), "right upper arm": (12, 14), "left thigh": (23, 25), "right thigh": (24, 26)}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "dancer"
    start, end, per_second = JOBS[name]
    ask = vision.PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(fetch(MODEL, DATA / "models/pose_landmarker_heavy.task"))),
                                       running_mode=vision.RunningMode.VIDEO)
    film, flat, room = frames(name, start, end, per_second), [], []
    h, w = film[0].shape[:2]
    with vision.PoseLandmarker.create_from_options(ask) as net:
        for i, picture in enumerate(film):
            a = net.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=picture[..., ::-1].copy()), round(i * 1000 / per_second))
            if a.pose_landmarks:
                flat.append([[p.x * w, p.y * h, p.visibility] for p in a.pose_landmarks[0]])
                room.append([[p.x, p.y, p.z] for p in a.pose_world_landmarks[0]])
            else:
                flat.append(np.full((33, 3), np.nan))
                room.append(np.full((33, 3), np.nan))
    flat, room = np.array(flat, np.float32), np.array(room, np.float32)
    np.savez_compressed(DATA / f"results/{name}_3d.npz", flat=flat, room=room, per_second=per_second)
    print(f"{name}: {len(film)} pictures, a person in {np.isfinite(room[:, 0, 0]).sum()} of them")
    for part, (i, j) in ARMS.items():
        in_room = 100 * np.linalg.norm(room[:, i] - room[:, j], axis=1)
        in_picture = np.linalg.norm(flat[:, i, :2] - flat[:, j, :2], axis=1)
        print(f"   {part:15s} in the picture {np.nanmin(in_picture):3.0f} to {np.nanmax(in_picture):3.0f} pixels long, "
              f"in 3D {np.nanpercentile(in_room, 5):2.0f} to {np.nanpercentile(in_room, 95):2.0f} centimetres")
