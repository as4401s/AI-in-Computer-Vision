"""21 points on a hand, and what the hand says. Gesture control in a few lines.

What it needs:   mediapipe (Apache 2.0), opencv-python; the model is fetched once (8 MB)
What to expect:  a film with the points (data/results/hand.mp4), and how many fingers are stretched in every picture
A finger is stretched when its tip is farther away from the wrist than its middle joint. This is a rule by us, not a network
"""
import pathlib

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from clips import fetch, frames

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
MODEL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
FINGERS = {"index finger": (8, 6), "middle finger": (12, 10), "ring finger": (16, 14), "little finger": (20, 18)}      # tip, middle joint
LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14),
         (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def stretched(P):
    """Which fingers are stretched? P: 21 points in 3D."""
    away = np.linalg.norm(P - P[0], axis=1)
    return [name for name, (tip, middle) in FINGERS.items() if away[tip] > 1.1 * away[middle]]


if __name__ == "__main__":
    file = fetch(MODEL, DATA / "models/hand_landmarker.task")
    ask = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(file)), num_hands=1,
                                       running_mode=vision.RunningMode.VIDEO)
    film, points, text = frames("hand", per_second=12), [], []
    h, w = film[0].shape[:2]
    out = cv2.VideoWriter(str(DATA / "results/hand.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 12, (w, h))
    with vision.HandLandmarker.create_from_options(ask) as net:
        for i, picture in enumerate(film):
            answer = net.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=picture[..., ::-1].copy()), i * 83)
            P = np.array([[p.x * w, p.y * h, p.z * w] for p in answer.hand_landmarks[0]]) if answer.hand_landmarks else np.full((21, 3), np.nan)
            points.append(P)
            text.append(stretched(P) if np.isfinite(P).all() else None)
            if text[-1] is not None:
                for a, b in LINES:
                    cv2.line(picture, *[tuple(int(v) for v in P[k, :2]) for k in (a, b)], (255, 213, 52), 4, cv2.LINE_AA)
                for p in P:
                    cv2.circle(picture, (int(p[0]), int(p[1])), 7, (63, 210, 255), -1, cv2.LINE_AA)
            out.write(picture)
    out.release()
    np.savez_compressed(DATA / "results/hand.npz", points=np.array(points, np.float32))
    found = [t for t in text if t is not None]
    print(f"{len(film)} pictures, a hand in {len(found)} of them")
    last = None
    for i, t in enumerate(text):
        if t is not None and t != last:
            print(f"   second {i / 12:4.1f}: {len(t)} stretched: {', '.join(t) or 'none'}")
            last = t
