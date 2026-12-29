"""one_film.py : one real film of a robot, one camera. How many shared motions does it need?

What it needs:   numpy, opencv-python, torch, transformers; point_model.py of part 26 (BootsTAPIR), and the film
                 data/robot_chess.mp4 (Pavel Danilyuk, Pexels License, see data/README.md)
What to expect:  some minutes. Points are followed through the film, and lifted into 3D with a depth network
                 (Depth Anything V2 Metric Indoor, small). Then we fit 1, 2, 3 ... shared motions to the 3D tracks,
                 like the start of Shape of Motion, and print how far the points are away from them.
                 The camera has no known lens, so the centimetres are only roughly right.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from torch.nn.functional import normalize, softmax

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE.parent / "data", HERE.parent / "data" / "out"
sys.path.append(str(next(HERE.parent.parent.glob("part-26*")) / "code"))
MOMENTS, STEP = 48, 2.5                                                   # 48 pictures, ten per second


def film():
    """The first five seconds. Here, the camera moves only a little."""
    video, pictures = cv2.VideoCapture(str(DATA / "robot_chess.mp4")), []
    while len(pictures) <= MOMENTS * STEP:
        pictures.append(video.read()[1])
    return [pictures[int(i * STEP)] for i in range(MOMENTS)]


def network_depth(pictures):
    """A depth in metres for every pixel, every picture alone."""
    from PIL import Image
    from transformers import pipeline
    tool, out = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", device=-1), []
    h, w = pictures[0].shape[:2]
    with torch.inference_mode():
        for p in pictures:
            d = tool(Image.fromarray(p[..., ::-1]))["predicted_depth"].squeeze().numpy()
            out.append(cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR))
    return np.array(out)


def lift(places, maps):
    """Pixels [point, picture, 2] and depth pictures -> places in the room [point, picture, 3] in centimetres."""
    n, t = places.shape[:2]
    h, w = maps.shape[1:]
    x, y = places[..., 0].round().astype(int), places[..., 1].round().astype(int)
    x, y = x.clip(6, w - 7), y.clip(6, h - 7)
    around = [maps[np.arange(t)[None], y + j, x + i] for i in (-6, -3, 0, 3, 6) for j in (-6, -3, 0, 3, 6)]
    d = np.percentile(around, 20, axis=0)                                 # at an edge, we want the robot, not the wall behind it
    board = places[:, 0, 1] > .69 * h                                     # the chess board stands still
    for m in range(t):
        a, b = np.polyfit(d[board, m], d[board, 0], 1)
        d[:, m] = a * d[:, m] + b
    smooth = np.hanning(9) / np.hanning(9).sum()                          # the depth of one point changes softly
    d = np.array([np.convolve(np.pad(row, 4, mode="edge"), smooth, "valid") for row in d])
    focal = 1.1 * h                                                       # a guess
    X = 100 * np.stack([(places[..., 0] - w / 2) / focal * d, (places[..., 1] - h / 2) / focal * d, d], -1)
    for m in range(t):                                                    # the camera moves a little: hold the board still
        R, step = rigid(X[board, m], X[board, 0])
        X[:, m] = X[:, m] @ R.T + step
    return X, np.linalg.norm(X - X[:, :1], axis=2).max(1) < 4


def rigid(a, b):
    """The turn and the step that bring the points a to the points b."""
    ma, mb = a.mean(0), b.mean(0)
    U, _, V = np.linalg.svd((b - mb).T @ (a - ma))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ V))]) @ V
    return R, mb - R @ ma


def shared_motions(tracks, count, rounds=600):
    """count motions for all points. Returns the fitted tracks and the strongest motion of every point."""
    n, t = tracks.shape[:2]
    middle = tracks[:, 0].mean(0)
    X = tracks - middle
    moves = (X - X[:, :1]).reshape(n, -1)                                 # points that move in the same way belong together
    group = kmeans2(np.c_[moves, X[:, 0] * 1.5], count, seed=3, minit="++")[1] if count > 1 else np.zeros(n, int)
    for _ in range(20):                                                   # fit every motion, then choose the best one for every point
        R, s = np.tile(np.eye(3), (count, t, 1, 1)), np.zeros((count, t, 3))
        for b in range(count):
            if (group == b).sum() > 3:
                for m in range(t):
                    R[b, m], s[b, m] = rigid(X[group == b, 0], X[group == b, m])
        every = np.einsum("btij,nj->bnti", R, X[:, 0]) + s[:, None]
        new = np.linalg.norm(every - X[None], axis=3).mean(2).argmin(0)
        if (new == group).all():
            break
        group = new
    # now mix: every point gets weights, and everything learns together
    weights = torch.full((n, count), -3.)
    weights[torch.arange(n), torch.tensor(group)] = 3.
    turns, steps = torch.tensor(R[..., :2].transpose(0, 1, 3, 2).reshape(count, t, 6)).float(), torch.tensor(s).float()
    truth, start = torch.tensor(X).float(), torch.tensor(X[:, 0]).float()
    learn = [x.requires_grad_() for x in (weights, turns, steps)]
    tune = torch.optim.Adam([dict(params=[weights], lr=.05), dict(params=[turns], lr=2e-3), dict(params=[steps], lr=.05)])
    for _ in range(rounds):
        w = softmax(weights, 1)
        a, b = torch.einsum("nb,bti->nti", w, turns).split(3, 2)
        a = normalize(a, dim=2)
        b = normalize(b - (a * b).sum(2, keepdim=True) * a, dim=2)
        turn = torch.stack([a, b, torch.linalg.cross(a, b)], 3)
        fit = torch.einsum("ntij,nj->nti", turn, start) + torch.einsum("nb,bti->nti", w, steps)
        loss = (fit - truth).norm(dim=2).mean() + .5 * (steps[:, 2:] - 2 * steps[:, 1:-1] + steps[:, :-2]).abs().mean()
        tune.zero_grad()
        loss.backward()
        tune.step()
    del learn
    return fit.detach().numpy() + middle, weights.argmax(1).numpy()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    pictures = film()
    file = OUT / "robot_tracks.npz"
    if not file.exists():
        from point_model import Points
        grey = cv2.cvtColor(pictures[0], cv2.COLOR_BGR2GRAY)
        first = cv2.goodFeaturesToTrack(grey, 420, .004, 13)[:, 0]
        places, seen = Points()([p[..., ::-1] for p in pictures], np.c_[np.zeros(len(first)), first])
        np.savez_compressed(file, places=places, seen=seen, maps=network_depth(pictures).astype(np.float16))
    z = np.load(file)
    good = z["seen"].mean(1) > .85
    places = z["places"][good]
    tracks, still = lift(places, z["maps"].astype(float))
    away = lambda fit: float(np.linalg.norm(fit - tracks, axis=2)[~still].mean())
    print("%d points, %d of them move, %d pictures" % (len(places), (~still).sum(), MOMENTS))
    curve, keep = [], {}
    for count in (1, 2, 3, 4, 5, 6, 8, 10):
        fit, group = shared_motions(tracks, count)
        curve.append((count, away(fit)))
        keep[f"fit{count}"], keep[f"group{count}"] = fit, group
        print("   %2d shared motions: the moving points are wrong by %4.1f centimetres" % curve[-1], flush=True)
    np.savez_compressed(OUT / "robot_motions.npz", places=places, tracks=tracks, still=still, **keep)
    (OUT / "robot_motions.json").write_text(json.dumps(curve))
