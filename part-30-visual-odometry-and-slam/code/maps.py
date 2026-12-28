"""Three maps of the same room: a few points (sparse), every pixel (dense), and names for the things (semantic).

Try it:          python maps.py                     (needs data/results/slam.npz from slam.py; about four minutes)
You need:        numpy, opencv-python, torch, torchvision, and the film of the office with its depth pictures
What comes out:  data/results/maps.npz with a dense, coloured cloud, and a name for many of its points
"""
import cv2
import numpy as np
import torch
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2

from slam import DATA, K, film, similar

BOX = .02                                                                 # the size of a small cube of the dense map: 2 centimetres


def things(net, names, im):
    """A picture of numbers: 0 for nothing, and the class for every pixel that belongs to a thing."""
    with torch.inference_mode():
        out = net([torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1).float() / 255])[0]
    label = np.zeros(im.shape[:2], np.uint8)
    for i in reversed(range(len(out["scores"]))):                         # the surest answer comes last and stays on top
        if out["scores"][i] > .6:
            label[out["masks"][i, 0].numpy() > .5] = int(out["labels"][i])
    return label


if __name__ == "__main__":
    files, times, truth, _ = film()
    S = dict(np.load(DATA / "results/slam.npz"))
    s, R0, t0 = similar(S["final"], S["truth"])                           # the map gets metres and a floor
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    net, names = maskrcnn_resnet50_fpn_v2(weights=weights).eval(), weights.meta["categories"]
    depth = sorted((DATA / "office/depth").glob("*.png"))
    P, C, L = [], [], []
    for file in depth[::8]:
        n = int(np.abs(S["times"] - float(file.stem)).argmin())
        if abs(S["times"][n] - float(file.stem)) > .02:
            continue
        im, z = cv2.imread(str(files[S["frames"][n]])), cv2.imread(str(file), -1) / 5000.
        label = things(net, names, im)
        v, u = np.mgrid[0:480:3, 0:640:3].reshape(2, -1)
        ok = (z[v, u] > .4) & (z[v, u] < 3.2)
        v, u = v[ok], u[ok]
        Y = np.c_[(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))] * z[v, u][:, None]
        P.append((Y @ (R0 @ S["turns"][n].T).T) + s * R0 @ S["final"][n] + t0)      # from this camera into the room
        C.append(im[v, u, ::-1]); L.append(label[v, u])
    P, C, L = np.vstack(P), np.vstack(C), np.concatenate(L)
    cube, first, back, count = np.unique(np.floor(P / BOX).astype(int), axis=0, return_index=True, return_inverse=True, return_counts=True)
    back = back.ravel()
    mean = lambda A: np.stack([np.bincount(back, A[:, d]) / count for d in range(3)], 1)
    votes = np.zeros((len(cube), 91), np.uint16)
    np.add.at(votes, (back, L), 1)
    name = votes[:, 1:].argmax(1) + 1
    name[votes[:, 1:].max(1) < .34 * count] = 0                           # at least a third of the looks must agree
    keep = count >= 2
    print(f"{len(P)} pixels become {keep.sum()} cubes of 2 centimetres; the sparse map has {len(S['X'])} points")
    for c in np.argsort(-np.bincount(name[keep], minlength=91))[:12]:
        if c:
            print(f"   {names[c]:14s} {np.sum(name[keep] == c):6d} cubes")
    np.savez_compressed(DATA / "results/maps.npz", X=mean(P)[keep].astype(np.float32), C=mean(C.astype(float))[keep].astype(np.uint8), L=name[keep].astype(np.uint8))
