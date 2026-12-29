"""many_views.py : Depth Anything 3 (the small model, 34 million parameters, Apache 2.0) with one photo and with eight photos.

What it needs:   numpy, opencv-python, torch, safetensors, einops, omegaconf, addict; the code and the numbers
                 of Depth Anything 3 and the film of the desk, see data/README.md
What to expect:  about a minute on a small computer. Eight photos alone: every photo has its own scale.
                 Eight photos together: one scale for all, and the places of the camera for free.

  python many_views.py
"""
import sys
import time

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

from photos import DATA

sys.path.insert(0, str(DATA / "depth-anything-3" / "src"))
from depth_anything_3.cfg import create_object, load_config    # noqa: E402
from depth_anything_3.registry import MODEL_REGISTRY           # noqa: E402

LENS = np.array([[520.9, 0, 325.1], [0, 521.0, 249.7], [0, 0, 1]])      # the camera of the film
BEND = np.array([.2312, -.7849, -.0033, -.0001, .9172])                 # how its lens bends straight lines
SIZE = (504, 378)                                                       # the size for the network, 14 pixels per patch


def film(step=8, count=8):
    """Eight photos, what the depth sensor measured, and the true places of the camera."""
    truth = np.array([r.split() for r in open(DATA / "desk/groundtruth.txt") if r[0] != "#"], float)
    sensors = sorted((DATA / "desk/depth").glob("*.png"))
    maps = cv2.initUndistortRectifyMap(LENS, BEND, None, LENS, (640, 480), cv2.CV_32FC1)
    out = []
    for file in sorted((DATA / "desk/rgb").glob("*.png")):
        t = float(file.stem)
        i = np.abs(truth[:, 0] - t).argmin()
        if abs(truth[i, 0] - t) < .02:                                  # only photos with a known place
            near = min(sensors, key=lambda f: abs(float(f.stem) - t))
            depth = cv2.imread(str(near), -1).astype(np.float32) / 5000
            depth = cv2.resize(cv2.remap(depth, *maps, cv2.INTER_NEAREST), SIZE, interpolation=cv2.INTER_NEAREST)
            out.append((cv2.undistort(cv2.imread(str(file)), LENS, BEND), depth, truth[i, 1:4]))
    return zip(*out[::step][:count])


def small_da3():
    """Builds the network and loads its numbers."""
    net = create_object(load_config(MODEL_REGISTRY["da3-small"])).eval()
    numbers = load_file(str(DATA / "da3-small" / "model.safetensors"))
    net.load_state_dict({k.removeprefix("model."): v for k, v in numbers.items()}, strict=False)
    return net


def prepare(picture):
    x = cv2.resize(picture, SIZE, interpolation=cv2.INTER_AREA)[..., ::-1] / 255.
    x = (x - [.485, .456, .406]) / [.229, .224, .225]
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


@torch.inference_mode()
def look(net, pictures):
    """All these photos at once: a depth for every pixel, and a camera for every photo."""
    batch = torch.stack([prepare(p) for p in pictures])[None]
    answer = net(batch, None, None, [], False, False, "saddle_balanced")
    return answer["depth"][0].numpy(), answer["extrinsics"][0].numpy()


def one_scale(answers, sensor):
    """The scale of every photo, and the error when all photos must share one scale."""
    own = np.array([np.median((s / a)[s > 0]) for a, s in zip(answers, sensor)])
    shared = np.median(own)
    miss = [100 * np.mean(np.abs(shared * a - s)[s > 0] / s[s > 0]) for a, s in zip(answers, sensor)]
    return own, np.array(miss)


def camera_places(cameras, truth):
    """The way of the camera, laid on the true way with one scale, one turn and one shift. Error in centimetres."""
    c = np.array([-e[:3, :3].T @ e[:3, 3] for e in cameras])
    a, b = c - c.mean(0), truth - truth.mean(0)
    U, S, Vt = np.linalg.svd(b.T @ a)
    flip = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    scale = np.trace(np.diag(S) @ flip) / (a ** 2).sum()
    return 100 * np.linalg.norm(scale * (U @ flip @ Vt @ a.T).T - b, axis=1)


if __name__ == "__main__":
    pictures, sensor, places = film()
    net = small_da3()
    alone = [look(net, [p])[0][0] for p in pictures]
    start = time.time()
    together, cameras = look(net, pictures)
    print("eight photos together: %.0f seconds" % (time.time() - start))
    for name, answers in {"alone": alone, "together": together}.items():
        own, miss = one_scale(answers, sensor)
        print(f"{name:9s} scale of every photo:", own.round(1), " error with one scale, in %:", miss.round().astype(int))
    print("places of the camera, error in cm:", camera_places(cameras, np.array(places)).round().astype(int),
          " length of the way: %.1f m" % np.linalg.norm(np.diff(places, axis=0), axis=1).sum())
