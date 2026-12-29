"""cameras.py : photos from the drone film, and the places of the camera (COLMAP, the old way of part 32).

What it needs:   numpy, opencv-python, torch, pycolmap, and the film data/church.mp4 (see data/README.md)
What to expect:  about 15 minutes. Then data/out/cameras holds 144 photos, their cameras and about 77,000 points.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pycolmap
import torch

DATA = Path(__file__).resolve().parents[1] / "data"
WORK = DATA / "out" / "cameras"


def find_cameras(film, count=144):
    """Takes photos from a film, compares neighbours, and finds all cameras."""
    (WORK / "photos").mkdir(parents=True, exist_ok=True)
    video = cv2.VideoCapture(str(film))
    want = set(np.linspace(0, video.get(cv2.CAP_PROP_FRAME_COUNT) - 3, count).round().astype(int).tolist())
    number = index = 0
    while True:
        good, photo = video.read()
        if not good:
            break
        if index in want:
            cv2.imwrite(str(WORK / "photos" / f"{number:03d}.jpg"), photo, [1, 97])
            number += 1
        index += 1
    data = WORK / "all.db"
    data.unlink(missing_ok=True)
    pycolmap.extract_features(data, WORK / "photos", camera_mode=pycolmap.CameraMode.SINGLE)
    pairs = pycolmap.SequentialPairingOptions()
    pairs.overlap, pairs.quadratic_overlap = 8, True                  # neighbours, and some photos further away
    pycolmap.match_sequential(data, pairing_options=pairs)
    return pycolmap.incremental_mapping(data, WORK / "photos", WORK)


def load_cameras(width, work=WORK):
    """All photos with the same small size, and where the camera was. The middle of all cameras is the middle of the world."""
    model = max((pycolmap.Reconstruction(d) for d in Path(work).iterdir() if d.name.isdigit()), key=lambda m: m.num_reg_images())
    lens = list(model.cameras.values())[0]
    focal, cx, cy, bend = lens.params
    K, small = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.]]), width / lens.width
    straight = K.copy()                                               # straight photos have black corners, so we zoom in a little
    white = np.full((lens.height, lens.width), 255, np.uint8)
    while cv2.undistort(white, K, np.array([bend, 0, 0, 0.]), None, straight).min() < 255:
        straight[0, 0] = straight[1, 1] = straight[0, 0] * 1.002
    images = sorted((i for i in model.images.values() if i.has_pose), key=lambda i: i.name)
    pose = [i.cam_from_world().matrix() for i in images]
    place = np.array([-m[:, :3].T @ m[:, 3] for m in pose])
    middle, size = place.mean(0), np.linalg.norm(place - place.mean(0), axis=1).max()
    out = []
    for image, m, p in zip(images, pose, place):
        photo = cv2.undistort(cv2.imread(f"{work}/photos/{image.name}"), K, np.array([bend, 0, 0, 0.]), None, straight)
        photo = cv2.resize(photo, (width, round(lens.height * small)), interpolation=cv2.INTER_AREA)[..., ::-1]
        out.append(dict(photo=torch.tensor(photo / 255.).float(), turn=torch.tensor(m[:, :3].T).float(),
                        place=torch.tensor((p - middle) / size).float(), name=image.name))
    return out, straight[0, 0] * small


if __name__ == "__main__":
    pycolmap.logging.minloglevel = 2
    start = time.time()
    models = find_cameras(sys.argv[1] if len(sys.argv) > 1 else DATA / "church.mp4")
    for model in models.values():
        print("%d cameras, %d points, %.0f minutes" % (model.num_reg_images(), model.num_points3D(), (time.time() - start) / 60))
