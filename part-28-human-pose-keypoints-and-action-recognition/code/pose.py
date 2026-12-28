"""Where is the elbow? First a network finds the people, then ViTPose finds 17 points on every one of them (top-down).

What it needs:   torch, transformers, opencv-python. The networks are fetched once: RT-DETR v2 (80 MB) and ViTPose (340 MB), both Apache 2.0
What to expect:  a film with a stick figure on every person (data/results/*.mp4), and the points as numbers (data/results/*.npz)
Try it:          python pose.py dancer          (or: two, four, worker, van, wave, gait, skate)
"""
import pathlib
import sys

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection, AutoProcessor, VitPoseForPoseEstimation

from clips import frames

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "data/results"
NAMES = ["nose", "left eye", "right eye", "left ear", "right ear", "left shoulder", "right shoulder", "left elbow", "right elbow",
         "left wrist", "right wrist", "left hip", "right hip", "left knee", "right knee", "left ankle", "right ankle"]
BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6)]
JOBS = {"dancer": (0, 24, 12.5), "two": (0, 16, 12.5), "four": (0, 10, 12.5), "worker": (0, 10, 10), "van": (0, 13, 12.5),
        "wave": (0, 7.4, 15), "gait": (2.6, 7.6, 25), "skate": (3, 10, 12.5)}


class Finder:
    """RT-DETR: boxes around all people in a picture."""
    def __init__(self, name="PekingU/rtdetr_v2_r18vd"):
        self.prepare, self.net = AutoImageProcessor.from_pretrained(name), AutoModelForObjectDetection.from_pretrained(name).eval()

    @torch.inference_mode()
    def __call__(self, picture, sure=.5):
        answer = self.net(**self.prepare(picture[..., ::-1].copy(), return_tensors="pt"))
        found = self.prepare.post_process_object_detection(answer, target_sizes=[picture.shape[:2]], threshold=sure)[0]
        keep = found["labels"] == 0                                                            # 0 = a person
        return found["boxes"][keep].numpy()                                                    # left, top, right, bottom


class Pose:
    """ViTPose: a Vision Transformer with a very small head. One heatmap for every point."""
    def __init__(self, name="usyd-community/vitpose-base-simple"):
        self.prepare, self.net = AutoProcessor.from_pretrained(name), VitPoseForPoseEstimation.from_pretrained(name).eval()

    @torch.inference_mode()
    def __call__(self, picture, boxes, heatmaps=False):
        """Points [person, 17, x and y], how sure [person, 17], and, if you like, the heatmaps [person, 17, 64, 48]."""
        if len(boxes) == 0:
            return np.zeros((0, 17, 2)), np.zeros((0, 17)), None
        wide = np.c_[boxes[:, :2], boxes[:, 2:] - boxes[:, :2]]                                # left, top, width, height
        answer = self.net(**self.prepare(picture[..., ::-1].copy(), boxes=[wide], return_tensors="pt"))
        people = self.prepare.post_process_pose_estimation(answer, boxes=[wide])[0]
        return (np.stack([p["keypoints"].numpy() for p in people]), np.stack([p["scores"].numpy() for p in people]),
                answer.heatmaps.numpy() if heatmaps else None)


def stick_figure(picture, points, sure, least=.35):
    out = picture.copy()
    for P, s in zip(points, sure):
        for i, j in BONES:
            if min(s[i], s[j]) > least:
                cv2.line(out, *[tuple(int(v) for v in P[k]) for k in (i, j)], (255, 213, 52), 4, cv2.LINE_AA)
        for k in range(5, 17):
            if s[k] > least:
                cv2.circle(out, tuple(int(v) for v in P[k]), 6, (63, 210, 255), -1, cv2.LINE_AA)
    return out


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "dancer"
    start, end, per_second = JOBS[name]
    film, finder, pose = frames(name, start, end, per_second), Finder(), Pose()
    RESULTS.mkdir(parents=True, exist_ok=True)
    h, w = film[0].shape[:2]
    out = cv2.VideoWriter(str(RESULTS / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), per_second, (w, h))
    numbers = []
    for i, picture in enumerate(film):
        boxes = finder(picture)
        points, sure, _ = pose(picture, boxes)
        out.write(stick_figure(picture, points, sure))
        numbers += [[i, *box, *np.c_[P, s].ravel()] for box, P, s in zip(boxes, points, sure)]
    out.release()
    numbers = np.array(numbers)
    np.savez_compressed(RESULTS / f"{name}.npz", people=numbers.astype(np.float32), per_second=per_second)
    print(f"{name}: {len(film)} pictures, {len(numbers)} stick figures, on average {numbers[:, 7::3].mean():.2f} sure")
