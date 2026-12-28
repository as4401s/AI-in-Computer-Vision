"""We train a small heatmap head on top of a frozen backbone: from a photo of a person to 17 heatmaps.

What it needs:   torch, transformers, opencv-python; photos and keypoints of COCO val2017 in ../data/coco (see data/README.md)
What to expect:  about ten minutes. The heatmaps start as noise and become small hills on the joints.
                 At the end: how many points are right on people that the head has never seen, compared with ViTPose
"""
import json
import pathlib

import cv2
import numpy as np
import torch
from torch import nn
from transformers import AutoModel

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
TALL, WIDE = 224, 168                                                     # the crop: 16 x 12 patches of 14 pixels
MEAN, STD = torch.tensor([.485, .456, .406]), torch.tensor([.229, .224, .225])
SWAP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]         # in a mirror, left becomes right


def people(least=8):
    """All large people with at least 8 marked points: photo, box, points [17, x, y, is it marked?]."""
    J = json.loads((DATA / "coco/person_keypoints_val2017.json").read_text())
    out = []
    for a in J["annotations"]:
        file = DATA / f"coco/val2017/{a['image_id']:012d}.jpg"
        if a["num_keypoints"] >= least and not a["iscrowd"] and a["bbox"][3] > 90 and file.exists():
            out.append((file, np.array(a["bbox"]), np.array(a["keypoints"], float).reshape(17, 3)))
    return out


def crop(picture, box):
    """The person, 1.25 times larger than the box, always 224 x 168. Also returns the way from the photo to the crop."""
    x, y, w, h = box
    k = max(h / TALL, w / WIDE) * 1.25
    M = np.array([[1 / k, 0, WIDE / 2 - (x + w / 2) / k], [0, 1 / k, TALL / 2 - (y + h / 2) / k]])
    return cv2.warpAffine(picture, M, (WIDE, TALL), flags=cv2.INTER_AREA), M


def hills(points, seen, width=2.):
    """The targets: one map of 64 x 48 for every point, with a soft hill at the right place."""
    y, x = np.mgrid[0:64, 0:48]
    px, py = points[:, 0] * 48 / WIDE - .5, points[:, 1] * 64 / TALL - .5
    maps = np.exp(-((x - px[:, None, None]) ** 2 + (y - py[:, None, None]) ** 2) / (2 * width ** 2))
    return (maps * (seen[:, None, None] > 0)).astype(np.float32)


def head(channels=384):
    """Two steps that make the map twice as large, and one last layer with one map for every point."""
    return nn.Sequential(nn.ConvTranspose2d(channels, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(),
                         nn.ConvTranspose2d(256, 256, 4, 2, 1), nn.BatchNorm2d(256), nn.ReLU(), nn.Conv2d(256, 17, 1))


def top(maps):
    """The highest place in every map, as a pixel of the crop."""
    n, k, h, w = maps.shape
    i = maps.reshape(n, k, -1).argmax(-1).numpy()
    return np.stack([(i % w + .5) * WIDE / w, (i // w + .5) * TALL / h], -1)


def right(found, truth, seen, part=.1):
    """Right = closer than one tenth of the height of the crop without its border."""
    return (np.linalg.norm(found - truth, axis=-1) < part * TALL / 1.25)[seen]


if __name__ == "__main__":
    torch.manual_seed(0)
    all_ = people()
    photos = sorted({p[0] for p in all_})
    test = set(photos[::6])                                               # every sixth photo is only for the test
    backbone = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    F, T, S, P, C, is_test, who = [], [], [], [], [], [], []
    for file, box, points in all_:
        c, M = crop(cv2.imread(str(file)), box)
        p = np.c_[points[:, :2], np.ones(17)] @ M.T
        for mirror in ((0,) if file in test else (0, 1)):
            q, s = (p, points[:, 2]) if not mirror else (np.c_[WIDE - p[:, 0], p[:, 1]][SWAP], points[SWAP, 2])
            C.append(c[:, ::-1] if mirror else c)
            P.append(q)
            S.append(s > 0)
            T.append(hills(q, s))
            is_test.append(file in test)
            who.append((file.name, [float(v) for v in box]))
    with torch.inference_mode():
        for i in range(0, len(C), 32):
            x = (torch.from_numpy(np.stack(C[i:i + 32])[..., ::-1].copy()).float() / 255 - MEAN) / STD
            f = backbone(x.permute(0, 3, 1, 2)).last_hidden_state[:, 1:]
            F.append(f.transpose(1, 2).reshape(-1, 384, 16, 12).half())
    F, T, S, P, is_test = torch.cat(F).float(), torch.from_numpy(np.stack(T)), np.stack(S), np.stack(P), np.array(is_test)
    learn, check = np.where(~is_test)[0], np.where(is_test)[0]
    print(f"{len(photos)} photos; {len(learn)} crops to learn from (with their mirror images), {len(check)} people for the test")

    net = head()
    print(f"the head has {sum(p.numel() for p in net.parameters()) / 1e6:.1f} million numbers, the frozen backbone 22 million")
    steps, best = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05), []
    rate = torch.optim.lr_scheduler.OneCycleLR(steps, 2e-3, total_steps=600)
    seen = torch.from_numpy(S).float()[:, :, None, None]
    keep, told = {}, 0
    for step in range(601):
        if step in (0, 10, 30, 60, 100, 200, 300, 400, 500, 600):
            net.eval()
            with torch.inference_mode():
                maps = torch.cat([net(F[check[i:i + 64]]) for i in range(0, len(check), 64)])
            score = right(top(maps), P[check], S[check]).mean()
            keep[step] = maps[:, :].half().numpy()
            print(f"   step {step:3d}: {100 * score:.0f} % of the points are right")
            net.train()
        if step == 600:
            break
        b = learn[torch.randint(len(learn), (32,)).numpy()]
        loss = (((net(F[b]) - T[b]) ** 2) * seen[b]).mean() * 100
        steps.zero_grad()
        loss.backward()
        steps.step()
        rate.step()
    np.savez_compressed(DATA / "results/head.npz", **{f"step_{k}": v for k, v in keep.items()}, points=P[check], seen=S[check])
    (DATA / "results/head_people.json").write_text(json.dumps([who[i] for i in check]))
    torch.save(net.state_dict(), DATA / "results/head.pt")

    from pose import Pose
    pose, found = Pose(), []
    for i in check:
        name, (x, y, w, h) = who[i]
        photo = cv2.imread(str(DATA / "coco/val2017" / name))
        points, _, _ = pose(photo, np.array([[x, y, x + w, y + h]]))
        found.append(np.c_[points[0], np.ones(17)] @ crop(photo, (x, y, w, h))[1].T)
    print(f"ViTPose on the same people: {100 * right(np.stack(found), P[check], S[check]).mean():.0f} % of the points are right")
