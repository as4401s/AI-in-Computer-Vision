"""A real desk: everything stands still, and only the camera walks. Do our 3D points stand still, too?

What it needs:   torch, transformers, opencv-python; point_model.py of part 26 (BootsTAPIR); 13 seconds of the film
                 freiburg2_desk of the TUM RGB-D dataset (CC BY 4.0) in ../data/desk, see data/README.md
What to expect:  64 points on the desk, 65 pictures. Every point is lifted into 3D with the known camera and a depth:
                 1. from a depth sensor   2. from a network that looks at every picture alone (Depth Anything V2, small)
                 3. the same network, with one scale and one shift for every picture
                 A point that stands still should always have the same place in the world. We measure how far it moves away
"""
import pathlib
import sys

import cv2
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / "data"
sys.path.append(str(next(HERE.parent.parent.glob("part-26*")) / "code"))
FX, FY, CX, CY = 520.9, 521.0, 325.1, 249.7                              # the lens of this camera, from the dataset
FROM, SECONDS, PER_SECOND = 1311868174.5, 13, 5


def nearest(names, time):
    return min(names, key=lambda f: abs(float(f.stem) - time))


def desk():
    """Pictures, sensor depths in metres (0 = no answer), and the true camera: turn R [t,3,3] and place eye [t,3]."""
    colour, depth = sorted((DATA / "desk/rgb").glob("*.png")), sorted((DATA / "desk/depth").glob("*.png"))
    truth = np.loadtxt(DATA / "desk/groundtruth.txt")
    film, sensor, R, eye = [], [], [], []
    for t in FROM + np.arange(SECONDS * PER_SECOND) / PER_SECOND:
        file = nearest(colour, t)
        t = float(file.stem)
        film.append(cv2.imread(str(file)))
        sensor.append(cv2.imread(str(nearest(depth, t)), cv2.IMREAD_UNCHANGED) / 5000)
        row = truth[np.abs(truth[:, 0] - t).argmin()]
        x, y, z, w = row[4:]
        R.append([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        eye.append(row[1:4])
    return film, np.array(sensor), np.array(R), np.array(eye)


def network_depth(film):
    """Depth Anything V2 for rooms, small: a depth in metres for every pixel, every picture alone."""
    import torch
    from transformers import pipeline
    from PIL import Image
    tool = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf", device=-1)
    out = []
    with torch.inference_mode():
        for p in film:
            d = tool(Image.fromarray(p[..., ::-1]))["predicted_depth"].squeeze().numpy()
            out.append(cv2.resize(d.astype(np.float32), (640, 480), interpolation=cv2.INTER_LINEAR))
    return np.array(out)


def lift(places, depth, R, eye):
    """Pixel [point, picture, 2] and depth [point, picture] -> a place in the world [point, picture, 3]."""
    camera = np.stack([(places[..., 0] - CX) / FX * depth, (places[..., 1] - CY) / FY * depth, depth], -1)
    return np.einsum("tij,ptj->pti", R, camera) + eye


def read(depth, places):
    """The depth at every point: the middle value of a small window."""
    out = np.full(places.shape[:2], np.nan)
    for p, i in np.ndindex(out.shape):
        x, y = places[p, i].round().astype(int)
        if 2 <= x < 638 and 2 <= y < 478:
            w = depth[i, y - 1:y + 2, x - 1:x + 2]
            out[p, i] = np.median(w[w > 0]) if (w > 0).sum() > 4 else np.nan
    return out


def line(x, y):
    """y = a * x + b, fitted so that a few wrong points do not disturb (points far away from the line count less)."""
    A, w = np.c_[x, np.ones(len(x))], np.ones(len(x))
    for _ in range(15):
        a, b = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(np.abs(a * x + b - y), .02))
    return a, b


def repair(depth, places, R, eye, rounds=20):
    """One scale and one shift for every picture, so that every point stays at one place of the world."""
    fixed = depth.copy()
    for _ in range(rounds):
        home = np.nanmedian(lift(places, fixed, R, eye), 1)                                    # one place for the whole film
        goal = np.einsum("tji,ptj->pti", R, home[:, None] - eye)[..., 2]                       # so far away it should be
        for t in range(depth.shape[1]):
            ok = np.isfinite(depth[:, t])
            if ok.sum() > 5:
                a, b = line(depth[ok, t], goal[ok, t])
                fixed[:, t] = a * depth[:, t] + b
    return fixed


if __name__ == "__main__":
    from point_model import Points
    film, sensor, R, eye = desk()
    first = cv2.goodFeaturesToTrack(cv2.cvtColor(film[0], cv2.COLOR_BGR2GRAY), 64, .02, 22)[:, 0]
    places, seen = Points()([p[..., ::-1] for p in film], np.c_[np.zeros(len(first)), first])
    maps = network_depth(film)
    both = {"depth sensor": read(sensor, places), "network, picture alone": read(maps, places)}
    for d in both.values():
        d[~seen] = np.nan
    far = np.isnan(both["depth sensor"]) | (both["depth sensor"] > 4)                          # the sensor is good up to 4 metres
    for d in both.values():
        d[far] = np.nan
    good = np.isfinite(both["depth sensor"]).sum(1) > 20
    both = {k: d[good] for k, d in both.items()}
    places, seen = places[good], seen[good]
    both["+ scale and shift"] = repair(both["network, picture alone"], places, R, eye)
    walk = 100 * np.linalg.norm(np.diff(eye, axis=0), axis=1).sum()
    print(f"{good.sum()} of {len(first)} points, {len(film)} pictures, the camera walks {walk / 100:.1f} m")
    out = {}
    for name, d in both.items():
        P = lift(places, d, R, eye)
        away = 100 * np.linalg.norm(P - np.nanmedian(P, 1, keepdims=True), axis=2)
        jump = 100 * np.linalg.norm(np.diff(P, axis=1), axis=2)
        out[name] = P
        print(f"   {name:24s} away from its usual place {np.nanmedian(away):5.1f} cm, jump from picture to picture {np.nanmedian(jump):5.1f} cm")
    np.savez_compressed(DATA / "results/desk.npz", places=places, seen=seen, **{k.split(",")[0].replace(" ", "_").replace("+_", ""): v for k, v in out.items()},
                        depths=np.array(list(both.values())), R=R, eye=eye)
