"""From a word to a place for the fingers: an open detector finds the thing in the picture, and the depth says where to hold it.

One picture from the camera on the wall, one depth picture, and a sentence. Nothing here was trained on these things.

    python word_to_grasp.py                       # a green mug
    python word_to_grasp.py "a yellow school bus"
    python word_to_grasp.py "a green mug" picture.jpg depth.png camera.json       # your own pictures

Needs: pip install torch transformers. The detector OWLv2 (Google, Apache 2.0) has 0.6 GB.
"""
import json, os, sys
import cv2
import numpy as np
import torch
from transformers import Owlv2Processor, Owlv2ForObjectDetection
from grasp import height_map, plan, to_world, draw

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.path.join(HERE, "..", "data", "table")
MODEL = os.environ.get("OWL", "google/owlv2-base-patch16-ensemble")


class Detector:
    """you say what you want, and it gives you the best box. It knows no fixed list of things"""
    def __init__(self):
        self.prepare = Owlv2Processor.from_pretrained(MODEL)
        self.model = Owlv2ForObjectDetection.from_pretrained(MODEL).eval()

    def __call__(self, picture, words):
        x = self.prepare(text=[["a photo of " + words]], images=picture, return_tensors="pt")
        with torch.no_grad():
            o = self.model(**x)
        score = torch.sigmoid(o.logits[0, :, 0])                   # 3,600 boxes: how well does each one fit to the words?
        i = int(score.argmax())
        cx, cy, w, h = o.pred_boxes[0, i].numpy() * max(picture.shape[:2])
        self.score = float(score[i])
        return [float(cx - w / 2), float(cy - h / 2), float(cx + w / 2), float(cy + h / 2)]


def depth_to_points(depth, camera, box):
    """every pixel in the box becomes a 3D point in the world of the robot. That's where the calibration is needed"""
    h, w = depth.shape
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    v, u = np.mgrid[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    z = depth[v, u]
    P = np.stack([(u + .5 - w / 2) * z / camera["focal"], (v + .5 - h / 2) * z / camera["focal"], z], -1)     # for the camera
    P = (P @ np.array(camera["turn"]).T + np.array(camera["place"])).reshape(-1, 3)                           # for the robot
    above = P[P[:, 2] > .01]                                       # higher than the table
    return P, np.median(above[:, :2], 0)


def best_grasp(heights, middle):
    """the best place, the angle in degrees, and how wide the fingers have to open in millimetres"""
    g = plan(heights)[0]
    return to_world(g, middle), round(np.degrees(g[3])), round(g[4] * 1000)


if __name__ == "__main__":
    words = sys.argv[1] if len(sys.argv) > 1 else "a green mug"
    files = sys.argv[2:5] if len(sys.argv) > 4 else [os.path.join(TABLE, f) for f in ("picture.jpg", "depth.png", "camera.json")]
    picture = cv2.imread(files[0])[:, :, ::-1].copy()
    depth = cv2.imread(files[1], -1) / 10000                       # one step = 0.1 millimetres
    camera = json.load(open(files[2]))
    detector = Detector()

    box = detector(picture, words)
    points, middle = depth_to_points(depth, camera, box)
    heights = height_map(points, middle)            # 1 field = 2 mm
    place, angle, opening = best_grasp(heights, middle)
    print("place", place.round(2), "\nangle", angle, "\nopen ", opening)

    I = picture[:, :, ::-1].copy()
    cv2.rectangle(I, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (80, 230, 120), 4)
    M = cv2.resize(draw(heights, plan(heights)[0]), (I.shape[0], I.shape[0]))
    cv2.imwrite("word_to_grasp.png", np.hstack([I, M]))
    print(f"\n(metres, degrees, millimetres)\n'{words}': score {detector.score:.2f}, box {[round(v) for v in box]}. The picture: word_to_grasp.png")
