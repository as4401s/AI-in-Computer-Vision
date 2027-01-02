"""map3d.py : layer 2. From flat photos to one map in metres, with names on it.

  1. one pass of a network gives a depth picture and a camera for every photo (Depth Anything 3 Base, like VGGT)
  2. four printed markers on the table give the metres
  3. the outlines of layer 1 cut the points into things, and all photos vote for the name
  4. every small cube of space is free, full, or never seen

What it needs:   numpy, scipy, opencv-python, torch, safetensors, einops, omegaconf, addict, and Depth Anything 3 (see data/README.md)
What to expect:  two or three minutes for 48 photos, and a file map.npz in the folder of the photos

  python map3d.py ../data/table1
"""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
MARKERS = {0: (.86, -.68), 1: (.86, .68), 2: (.06, -.68), 3: (.06, .68)}     # the middle of every marker on the table, metres
MARKER_SIZE = .09
TABLE = (-.29, .95, -.85, .85, .012, .60)                                     # the space above the table: x, y and z from ... to ...
CUBE = .01                                                                    # the map has cubes of one centimetre


def one_pass(photos, model=os.environ.get("DA3_NUMBERS", DATA / "da3-base"), code=os.environ.get("DA3_CODE", DATA / "depth-anything-3" / "src")):
    """All photos go in together. Out come depth, a camera and a lens for every photo, but not in metres yet."""
    import torch
    from safetensors.torch import load_file
    if not hasattr(torch.jit, "script"):                                       # newer versions of PyTorch have no torch.jit.script any more
        torch.jit.script = lambda f, *a, **k: f
    sys.path.insert(0, str(code))
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.registry import MODEL_REGISTRY
    net = create_object(load_config(MODEL_REGISTRY["da3-base"])).eval()
    net.load_state_dict({k.removeprefix("model."): v for k, v in load_file(str(Path(model) / "model.safetensors")).items()}, strict=False)
    H, W = photos[0].shape[:2]
    high = round((720 * H / W) ** .5)                                          # about 720 squares of 14 x 14 pixels for every photo
    size = (round(high * W / H) * 14, high * 14)
    x = np.array([cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in photos]) / 255.
    x = torch.tensor(((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(0, 3, 1, 2)).float()[None]
    with torch.inference_mode():
        out = net(x, None, None, [], False, False, "first")
    return {k: out[k][0].float().numpy() for k in ("depth", "depth_conf", "extrinsics", "intrinsics")}


def pointmap(depth, view, lens, scale=1., turn=np.eye(3), shift=np.zeros(3)):
    """A place for every pixel: along its ray, as far as the depth says. Then into the numbers of the robot."""
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    ray = np.stack([(u + .5 - lens[0, 2]) / lens[0, 0], (v + .5 - lens[1, 2]) / lens[1, 1], np.ones_like(depth)], -1)
    return scale * ((ray * depth[..., None] - view[:3, 3]) @ view[:3, :3]) @ turn.T + shift


def lay_on(a, b):
    """The best scale, turn and shift that lays the places a on the places b."""
    p, q = a - a.mean(0), b - b.mean(0)
    U, S, Vt = np.linalg.svd(q.T @ p)
    flip = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    turn = U @ flip @ Vt
    scale = np.trace(np.diag(S) @ flip) / (p ** 2).sum()
    return scale, turn, b.mean(0) - scale * turn @ a.mean(0)


def metres(photos, answer):
    """The markers: we know where their corners really are. And where does the network think they are? All photos look at them together."""
    reader = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    h, w = answer["depth"].shape[1:]
    s, rays = MARKER_SIZE / 2, {}
    for photo, view, lens in zip(photos, answer["extrinsics"], answer["intrinsics"]):
        corners, names, _ = reader.detectMarkers(cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY))
        for quad, name in zip(corners, [] if names is None else names.ravel()):
            x, y = MARKERS.get(int(name), (None, None))
            if x is None:
                continue
            for (u, v), (dx, dy) in zip(quad[0], ((-s, -s), (-s, s), (s, s), (s, -s))):          # top left, top right, bottom right, bottom left
                u, v = (u + .5) * w / photo.shape[1], (v + .5) * h / photo.shape[0]
                way = np.array([(u - lens[0, 2]) / lens[0, 0], (v - lens[1, 2]) / lens[1, 1], 1]) @ view[:3, :3]
                rays.setdefault((x + dx, y + dy, 0), []).append((-view[:3, :3].T @ view[:3, 3], way / np.linalg.norm(way)))
    guess, truth = [], []
    for place, L in rays.items():                                              # many rays to one corner: where do they meet?
        if len(L) >= 3:
            flat, trust = [np.eye(3) - np.outer(d, d) for _, d in L], np.ones(len(L))
            for _ in range(10):                                                # a ray that misses the others counts less and less
                point = np.linalg.solve(sum(t * f for t, f in zip(trust, flat)), sum(t * f @ c for t, f, (c, _) in zip(trust, flat, L)))
                trust = 1 / np.array([np.linalg.norm(f @ (point - c)) + 1e-4 for f, (c, _) in zip(flat, L)])
            guess.append(point)
            truth.append(place)
    guess, truth = np.array(guess), np.array(truth, float)
    scale, turn, shift = lay_on(guess, truth)
    return scale, turn, shift, np.linalg.norm(scale * guess @ turn.T + shift - truth, axis=1), sum(map(len, rays.values()))


def adjusted(answer, folder):
    """After adjust.py: the exact cameras, and every depth picture gets the scale that fits the corners."""
    z = np.load(folder / "cameras.npz")
    h, w = answer["depth"].shape[1:]
    lens = z["K"] * [[w / z["width"]], [h / z["height"]], [1]]
    depth = answer["depth"].copy()
    for i, view in enumerate(z["views"]):
        mine = z["ci"] == i
        if mine.sum() < 8:                                                      # too few corners: leave this photo as it is
            continue
        far = (z["points"][z["pi"][mine]] @ view[2, :3]) + view[2, 3]
        u, v = (z["uv"][mine] * [w / z["width"], h / z["height"]] - .5).T.astype(np.float32)
        near = cv2.remap(depth[i], u[None], v[None], cv2.INTER_LINEAR)[0]
        depth[i] *= np.median(far / near)
    return dict(depth=depth, depth_conf=answer["depth_conf"], extrinsics=z["views"], intrinsics=np.repeat(lens[None], len(depth), 0))


def cubes(points):
    return np.unique(np.floor(points / CUBE).astype(int), axis=0)


def things(seen, maps, sure, inside, words, near=.02, wide=.4):
    """The same thing in many photos becomes one thing in the map. Every photo votes for its name."""
    found = []
    for name, (look, places, conf) in enumerate(zip(seen, maps, sure)):
        h, w = places.shape[:2]
        for number, (row, cut) in enumerate(zip(look["found"], look["cut"])):
            mask = np.unpackbits(cut, axis=-1).astype(bool)
            mask = cv2.resize(cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            p = places[mask & (conf > 0)]
            if len(p) < 25 or words[int(row[0])] == "robot arm":
                continue
            good = inside(p)
            if good.mean() < .6 or good.sum() < 25:                            # the boxes on the shelf behind are not on our table
                continue
            p = cubes(p[good]) * CUBE + CUBE / 2
            p = p[np.linalg.norm(p - np.median(p, 0), axis=1) < wide]
            best, where = .35, None
            for f in found:
                share = (f["tree"].query(p, distance_upper_bound=near)[0] < near).mean()
                if share > best:
                    best, where = share, f
            if where is None:
                found.append(where := dict(votes={}, photos=set(), points={}, outlines=[]))
            where["votes"][int(row[0])] = where["votes"].get(int(row[0]), 0) + row[1]
            where["photos"].add(name)
            where["outlines"].append((name, number))
            for c in map(tuple, np.round(p / CUBE - .5).astype(int)):
                where["points"][c] = where["points"].get(c, 0) + 1
            where["tree"] = cKDTree(np.array(list(where["points"])) * CUBE + CUBE / 2)
    return found


def on_table(p):
    x0, x1, y0, y1, z0, z1 = TABLE
    return (p[..., 0] > x0) & (p[..., 0] < x1) & (p[..., 1] > y0) & (p[..., 1] < y1) & (p[..., 2] > z0) & (p[..., 2] < z1)


def tidy(found, words, photos):
    """Throws away what only very few photos have seen, and gives every thing a name, a middle and a size."""
    found = [f for f in found if len(f["photos"]) >= max(3, .12 * photos)]
    owner = {}                                                                 # two things want the same cube? the one that more photos have seen there gets it
    for k, f in enumerate(found):
        for c, n in f["points"].items():
            if n > owner.get(c, (0, 0))[0]:
                owner[c] = (n, k)
    out = []
    for k, f in enumerate(found):
        c = np.array([c for c, n in f["points"].items() if n >= max(2, .08 * len(f["photos"])) and owner[c][1] == k])
        if len(c) < 20:
            continue
        box = np.zeros(np.ptp(c, 0) + 3, bool)                                 # one thing is one piece: loose cubes don't belong to it
        box[tuple((c - c.min(0) + 1).T)] = True
        piece, _ = label(binary_dilation(box, iterations=1))
        mine = piece[tuple((c - c.min(0) + 1).T)]
        c = c[mine == np.bincount(mine).argmax()] * CUBE + CUBE / 2
        lo, hi = np.percentile(c, 1, 0) - CUBE / 2, np.percentile(c, 99, 0) + CUBE / 2
        name = max(f["votes"], key=f["votes"].get)
        out.append(dict(name=words[name], middle=((lo + hi) / 2).round(4).tolist(), low=lo.round(4).tolist(), high=hi.round(4).tolist(), photos=len(f["photos"]),
                        votes={words[k]: round(float(v), 2) for k, v in sorted(f["votes"].items(), key=lambda q: -q[1])}, cubes=c.round(4).tolist(), outlines=f["outlines"]))
    out.sort(key=lambda o: -o["photos"])
    return out


def pixel(points, view, lens, size):
    """Which pixel of a photo shows a point, and how far away is it? ok: is the point inside this photo at all?"""
    cam = points @ view[:3, :3].T + view[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        u, v = (cam[:, 0] / cam[:, 2] * lens[0, 0] + lens[0, 2]), (cam[:, 1] / cam[:, 2] * lens[1, 1] + lens[1, 2])
    ok = (cam[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < size[1]) & (v < size[0])
    return np.where(ok, u, 0).astype(int), np.where(ok, v, 0).astype(int), cam[:, 2], ok


def space(answer, scale, turn, shift, thick=.02):
    """For every cube above the table: does a photo look through it (free), does it touch something (full), or was it never seen?"""
    x0, x1, y0, y1, _, z1 = TABLE
    grid = np.stack(np.meshgrid(np.arange(x0, x1, CUBE), np.arange(y0, y1, CUBE), np.arange(0, z1, CUBE), indexing="ij"), -1) + CUBE / 2
    world = ((grid - shift) @ turn / scale).reshape(-1, 3)                     # back into the numbers of the network
    free, full = np.zeros(len(world), np.int16), np.zeros(len(world), np.int16)
    depths, views, lenses = answer["depth"], answer["extrinsics"], answer["intrinsics"]
    for depth, view, lens in zip(depths, views, lenses):
        u, v, far, ok = pixel(world, view, lens, depth.shape)
        gap = (depth[v, u] - far) * scale
        free += ok & (gap > thick)
        full += ok & (np.abs(gap) <= thick / 2)
    state = np.where(full > np.maximum(2, .5 * free), 2, np.where(free > 1, 1, 0))      # 2 full, 1 free, 0 never seen
    return state.astype(np.uint8).reshape(grid.shape[:3])


def leftovers(state, found):
    """Full cubes that belong to nothing with a name: the finder has missed something there. So they become a thing, too: unknown."""
    full = state == 2
    full[:, :, :4] = False                                                     # the table itself
    corner = np.array([TABLE[0], TABLE[2], 0])
    for t in found:
        lo, hi = (np.floor((np.array(t["low"]) - .03 - corner) / CUBE).astype(int), np.ceil((np.array(t["high"]) + .03 - corner) / CUBE).astype(int))
        full[max(0, lo[0]):hi[0], max(0, lo[1]):hi[1], :] = False
    piece, count = label(binary_dilation(full, iterations=1))
    out = []
    for k in range(1, count + 1):
        c = np.argwhere((piece == k) & full)
        if len(c) < 60 or c[:, 2].max() < 6:
            continue
        c = c * CUBE + corner + CUBE / 2
        lo, hi = np.percentile(c, 1, 0) - CUBE / 2, np.percentile(c, 99, 0) + CUBE / 2
        if max(hi - lo) > .45 or not on_table((lo + hi) / 2):
            continue
        lo[2] = 0
        out.append(dict(name="unknown", middle=((lo + hi) / 2).round(4).tolist(), low=lo.round(4).tolist(), high=hi.round(4).tolist(), photos=0, votes={"unknown": 0.}, cubes=c.round(4).tolist(), outlines=[]))
    return out


if __name__ == "__main__":
    from robot import surface, WAITING
    folder, start = Path(sys.argv[1]), time.time()
    files = sorted(f for f in folder.glob("*.jpg"))
    photos = [cv2.imread(str(f))[..., ::-1].copy() for f in files]
    store = folder / "pass.npz"
    if not store.exists():
        np.savez_compressed(store, **one_pass(photos))
    answer = dict(np.load(store))
    print(f"{len(photos)} photos, one pass: {time.time() - start:.0f} s")
    if (folder / "cameras.npz").exists():                                      # after adjust.py
        answer = adjusted(answer, folder)
    if (folder / "blobs.npz").exists():            # after splats.py: better cameras, and better depth
        from splats import exact_depth
        z = np.load(folder / "blobs.npz")
        depth, good = exact_depth(z)
        answer = dict(depth=depth, depth_conf=good.astype(np.float32), extrinsics=z["views"], intrinsics=np.repeat(z["K"][None], len(depth), 0))
    scale, turn, shift, miss, n = metres(photos, answer)
    print(f"1 unit of the network = {scale:.3f} metres, {n} corners of markers, the map is {miss.mean() * 1000:.1f} mm wrong there")
    maps = [pointmap(d, e, k, scale, turn, shift) for d, e, k in zip(answer["depth"], answer["extrinsics"], answer["intrinsics"])]
    limit = np.percentile(answer["depth_conf"], 15) if answer["depth_conf"].max() > 1 else .5
    edge = [cv2.dilate((np.abs(cv2.Laplacian(d, cv2.CV_32F, ksize=3)) > .05 * d).astype(np.uint8), np.ones((3, 3))) for d in answer["depth"]]
    sure = [(c > limit) & (e == 0) for c, e in zip(answer["depth_conf"], edge)]
    arm = cKDTree(surface(WAITING))
    is_robot = lambda p: arm.query(p, distance_upper_bound=.03)[0] < .03       # the arm knows its own shape, so it can leave itself out
    cams = np.array([scale * turn @ (-e[:3, :3].T @ e[:3, 3]) + shift for e in answer["extrinsics"]])
    seen = [dict(np.load(f.with_suffix(".seen.npz"))) for f in files if f.with_suffix(".seen.npz").exists()]
    out = []
    if len(seen) == len(files):
        words = [str(w) for w in seen[0]["words"]]
        out = tidy(things(seen, maps, sure, lambda p: on_table(p) & ~is_robot(p), words), words, len(photos))
    state = space(answer, scale, turn, shift)
    middle = np.argwhere(state == 2) * CUBE + np.array([TABLE[0], TABLE[2], 0]) + CUBE / 2
    own = middle[arm.query(middle, distance_upper_bound=.06)[0] < .06]         # the arm itself is not in its own way
    state[tuple(np.round((own - [TABLE[0], TABLE[2], 0]) / CUBE - .5).astype(int).T)] = 1
    out += leftovers(state, out)
    for o in out:
        size = (np.array(o["high"]) - o["low"]) * 100
        print(f"  {o['name']:16s} at x {o['middle'][0]:5.2f}  y {o['middle'][1]:5.2f}   {size[0]:3.0f} x {size[1]:2.0f} x {size[2]:2.0f} cm   {o['photos']:2d} photos   votes {o['votes']}")
    json.dump(out, open(folder / "things.json", "w"))
    print("cubes: %.0f %% free, %.0f %% full, %.0f %% never seen" % tuple(100 * (state == k).mean() for k in (1, 2, 0)))
    np.savez_compressed(folder / "map.npz", state=state, corner=(TABLE[0], TABLE[2], 0.), scale=scale, turn=turn, shift=shift, cams=cams)
    print(f"ready, {time.time() - start:.0f} s")
