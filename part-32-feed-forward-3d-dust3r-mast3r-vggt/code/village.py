"""village.py : the photos of the church, and the network. The other scripts use it.

What it needs:   numpy, opencv-python, torch, safetensors, einops, omegaconf, addict; the code and the numbers
                 of Depth Anything 3 and the drone film, see data/README.md
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file

DATA = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA / "depth-anything-3" / "src"))
from depth_anything_3.cfg import create_object, load_config    # noqa: E402
from depth_anything_3.registry import MODEL_REGISTRY           # noqa: E402

SIZE = (504, 280)                                               # the size for the network, 14 pixels per square


def photos(count, film="church.mp4", steps=48):
    """count photos from the film, with the same distance between them. 48 can be divided by 2, 4, 8, 16 and 24."""
    video = cv2.VideoCapture(str(DATA / film))
    last = video.get(cv2.CAP_PROP_FRAME_COUNT) - 40
    out = []
    for i in range(0, steps, steps // count):
        video.set(cv2.CAP_PROP_POS_FRAMES, round(i * last / steps))
        out.append(video.read()[1])
    return out


def base_da3():
    """Builds the network and loads its numbers: 135 million parameters, Apache 2.0."""
    net = create_object(load_config(MODEL_REGISTRY["da3-base"])).eval()
    numbers = load_file(str(DATA / "da3-base" / "model.safetensors"))
    net.load_state_dict({k.removeprefix("model."): v for k, v in numbers.items()}, strict=False)
    return net


def prepare(picture):
    x = cv2.resize(picture, SIZE, interpolation=cv2.INTER_AREA)[..., ::-1] / 255.
    x = (x - [.485, .456, .406]) / [.229, .224, .225]
    return torch.from_numpy(x.transpose(2, 0, 1)).float()


@torch.inference_mode()
def look(net, pictures):
    """All photos in one pass. The first photo is the middle of the world."""
    batch = torch.stack([prepare(p) for p in pictures])[None]
    answer = net(batch, None, None, [], False, False, "first")
    return {k: answer[k][0].float().numpy() for k in ("depth", "depth_conf", "extrinsics", "intrinsics")}


def pointmaps(answer):
    """Depth, camera and lens become a place for every pixel, in the room of the first camera."""
    out = []
    for depth, camera, lens in zip(answer["depth"], answer["extrinsics"], answer["intrinsics"]):
        v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
        ray = np.stack([(u - lens[0, 2]) / lens[0, 0], (v - lens[1, 2]) / lens[1, 1], np.ones_like(depth)], -1)
        out.append((ray * depth[..., None] - camera[:3, 3]) @ camera[:3, :3])
    return np.array(out)


def places(answer):
    """Where every camera stands."""
    return np.array([-c[:3, :3].T @ c[:3, 3] for c in answer["extrinsics"]])


def lay_on(a, b):
    """The best scale, turn and shift that lays the places a on the places b."""
    p, q = a - a.mean(0), b - b.mean(0)
    U, S, Vt = np.linalg.svd(q.T @ p)
    flip = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    turn = U @ flip @ Vt
    scale = np.trace(np.diag(S) @ flip) / (p ** 2).sum()
    return scale, turn, b.mean(0) - scale * turn @ a.mean(0)
