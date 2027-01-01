"""
From a folder of drone photos to one map   (Video 52)

What it does:  1. Where was every photo taken? Structure from motion with COLMAP. The satellites give it the real size.
               2. At which height do all photos agree? For every place on the ground, and every place listens to its neighbours.
               3. Every place gets its colour from the photo that looked most straight down on it: an orthomosaic.
What it needs: numpy, opencv-python, torch, pillow, pycolmap, and a folder of photos with satellite positions inside.
               The video uses "Aukerman", 77 photos, from the sample data of OpenDroneMap (CC0).
Run:           python make_map.py FOLDER_WITH_PHOTOS 0.25         0.25 = one place of the height map is 25 centimetres
               (step 1 takes 20 to 40 minutes, step 2 about 10 minutes. Everything is saved, so you can start again.)
What you see:  map.jpg and heights.png in the folder my_map/. The map in the video is the same idea with more care for
               the brightness of the photos and for the seams, and 8 times finer.
"""
import os
import pathlib
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

OUT = pathlib.Path("my_map")


# ---------------------------------------------------------------- 1. where was every photo taken?
def satellites(path):
    """The place that the drone wrote into the photo: latitude, longitude, height."""
    g = Image.open(path).getexif().get_ifd(0x8825)
    degrees = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return [degrees(g[2]) * (-1 if g[1] == "S" else 1), degrees(g[4]) * (-1 if g[3] == "W" else 1), float(g.get(6, 0))]


def cameras(folder):
    """COLMAP finds the points that are in several photos, and from them the place of every camera."""
    import pycolmap
    names = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    place = {n: satellites(folder / n) for n in names}
    if not (OUT / "metric").exists():
        db = OUT / "points.db"
        reader = pycolmap.ImageReaderOptions(camera_model="OPENCV")
        small = pycolmap.FeatureExtractionOptions(); small.max_image_size = 2400; small.sift.max_num_features = 5000; small.use_gpu = False
        pycolmap.extract_features(db, folder, image_names=names, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader, extraction_options=small)
        near = pycolmap.SpatialPairingOptions(); near.max_num_neighbors = 14; near.ignore_z = True
        cpu = pycolmap.FeatureMatchingOptions(); cpu.use_gpu = False
        pycolmap.match_spatial(db, pairing_options=near, matching_options=cpu)      # only photos that were taken close to each other
        best = max(pycolmap.incremental_mapping(db, folder, OUT).values(), key=lambda r: r.num_reg_images())
        # the real size: turn, shift and stretch everything until the cameras lie on the satellite positions
        lat, lon = np.mean([p[:2] for p in place.values()], 0)
        metres = lambda p: np.array([(p[1] - lon) * 111320 * np.cos(np.radians(lat)), (p[0] - lat) * 110574, p[2]])
        found = [i for i in best.images.values() if i.name in place]
        a, b = np.array([i.projection_center() for i in found]), np.array([metres(place[i.name]) for i in found])
        A, B = a.mean(0), b.mean(0)
        U, S, V = np.linalg.svd((b - B).T @ (a - A))
        D = np.diag([1, 1, np.sign(np.linalg.det(U @ V))])
        R, c = U @ D @ V, (S * np.diag(D)).sum() / ((a - A) ** 2).sum()
        best.transform(pycolmap.Sim3d(np.hstack([c * R, (B - c * R @ A)[:, None]])))
        print("the satellites are off by", np.linalg.norm(c * (a - A) @ R.T + B - b, axis=1).mean().round(2), "metres on average")
        (OUT / "metric").mkdir(parents=True); best.write(OUT / "metric")
    r = pycolmap.Reconstruction(OUT / "metric")
    points = np.array([p.xyz for p in r.points3D.values()])
    print(len(r.images), "of", len(names), "cameras,", len(points), "points")
    cams = []
    for i in r.images.values():
        c, P = r.cameras[i.camera_id], i.cam_from_world()
        cams.append(dict(name=i.name, K=c.calibration_matrix(), bend=np.array(c.params[4:8]), R=P.rotation.matrix(), t=P.translation, at=i.projection_center(), width=c.width))
    return cams, points


def load(cam, folder, width):
    """The photo, without the bending of the lens, and smaller."""
    photo = cv2.undistort(cv2.imread(str(folder / cam["name"])), cam["K"], cam["bend"])
    s = width / photo.shape[1]
    K = cam["K"].copy(); K[:2] *= s
    cam["P"] = torch.tensor(K @ np.c_[cam["R"], cam["t"]], dtype=torch.float32)
    return cv2.resize(photo, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def look_up(picture, cam, points):
    """Where are these points in the photo, and which colour is there?"""
    q = points @ cam["P"][:, :3].T + cam["P"][:, 3]
    u, v = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]
    h, w = picture.shape[-2:]
    grid = torch.stack([(u + .5) / w * 2 - 1, (v + .5) / h * 2 - 1], -1)
    inside = (u > 2) & (v > 2) & (u < w - 3) & (v < h - 3)
    return F.grid_sample(picture[None], grid[None], align_corners=False)[0], inside


# ---------------------------------------------------------------- 2. the heights
def average(x, k):
    return F.avg_pool2d(x, k, 1, k // 2, count_include_pad=False)


def disagreement(cams, pictures, gx, gy, heights, photos=7):
    """For every place and every height: how different are the photos that look most straight down? 0 = all the same."""
    far = torch.stack([torch.hypot(gx - c["at"][0], gy - c["at"][1]) for c in cams]).argsort(0)[:photos]
    cost = np.ones((len(heights), *gx.shape), np.float32)
    for k, z in enumerate(heights):
        points = torch.stack([gx, gy, torch.full_like(gx, float(z))], -1)
        seen = [look_up(p, c, points) for p, c in zip(pictures, cams)]
        G = torch.stack([s[0][0] for s in seen]).gather(0, far)[:, None]
        V = torch.stack([s[1].float() for s in seen]).gather(0, far)[:, None]
        total = 0
        for w in (5, 13):                                           # a small and a big window around the place
            n = average(V, w).clamp_min(1e-3)
            mean = average(G * V, w) / n
            spread = (average(G ** 2 * V, w) / n - mean ** 2).clamp_min(1e-6).sqrt() + .008
            Z = (G - mean) / spread * V                             # a bright and a dark photo can still agree
            S, m = Z.sum(0, keepdim=True), V.sum(0, keepdim=True)
            pairs = (S ** 2 - (Z ** 2).sum(0, keepdim=True)) / (m * (m - 1)).clamp_min(1)
            total = total + average(pairs, w) * (m > 1) / 2
        cost[k] = 1 - total[0, 0].numpy()
    return cost


def listen_to_neighbours(cost, small=.03, big=.35):
    """Neighbours usually have about the same height (semi-global matching, from four sides)."""
    def walk(A):
        L = A.copy()
        for i in range(1, A.shape[1]):
            before = L[:, i - 1]; m = before.min(0)
            q = np.minimum(before, m + big)                         # a big jump costs something
            q[1:] = np.minimum(q[1:], before[:-1] + small); q[:-1] = np.minimum(q[:-1], before[1:] + small)     # a small step costs less
            L[:, i] = A[:, i] + q - m
        return L
    other = cost.transpose(0, 2, 1)
    return walk(cost) + walk(cost[:, ::-1])[:, ::-1] + (walk(other) + walk(other[:, ::-1])[:, ::-1]).transpose(0, 2, 1)


# ---------------------------------------------------------------- 3. the colours
def straight_from_above(cams, pictures, gx, gy, Z, cell, x0, y0):
    """Every place takes its colour from the photo that looks most straight down, if nothing higher is in the way."""
    points, ground = torch.stack([gx, gy, torch.tensor(Z)], -1), torch.tensor(Z)[None, None]
    best, colour = torch.full(gx.shape, 1e9), torch.zeros(3, *gx.shape)
    for cam, picture in zip(cams, pictures):
        c, inside = look_up(picture, cam, points)
        at = torch.tensor(cam["at"], dtype=torch.float32)
        free = torch.ones_like(inside)
        for f in (.04, .08, .14, .22, .32):                         # walk from the ground towards the camera
            q = points + (at - points) * f
            g = torch.stack([(q[..., 0] - x0) / (cell * Z.shape[1]) * 2 - 1, (q[..., 1] - y0) / (cell * Z.shape[0]) * 2 - 1], -1)
            free &= ~(F.grid_sample(ground, g[None], align_corners=False)[0, 0] > q[..., 2] + .6)
        far = torch.hypot(gx - at[0], gy - at[1]) + (~free) * 1e4
        take = inside & (far < best)
        colour[:, take] = c[:, take]; best[take] = far[take]
    return colour.permute(1, 2, 0).numpy().astype(np.uint8)


if __name__ == "__main__":
    folder, cell = pathlib.Path(sys.argv[1]), float(sys.argv[2]) if len(sys.argv) > 2 else .25
    OUT.mkdir(exist_ok=True)
    cams, points = cameras(folder)
    at = np.array([c["at"] for c in cams])
    (x0, y0), (x1, y1) = at[:, :2].min(0) - 20, at[:, :2].max(0) + 20
    low, high = np.percentile(points[:, 2], [1, 99]) + [-2, 6]
    nx, ny = int((x1 - x0) / cell), int((y1 - y0) / cell)
    gy, gx = torch.meshgrid(torch.arange(ny) * cell + y0 + cell / 2, torch.arange(nx) * cell + x0 + cell / 2, indexing="ij")
    gx, gy = gx.float(), gy.float()
    heights = np.arange(low, high, max(.25, cell))
    print(f"{nx} x {ny} = {nx * ny:,} places, {len(heights)} heights")
    width = int(min(4896, cams[0]["K"][0, 0] and cams[0]["width"] * (at[:, 2].mean() - points[:, 2].mean()) / cams[0]["K"][0, 0] / cell))
    photos = [load(c, folder, width) for c in cams]                 # a photo pixel is now about as big as a place
    grey = [torch.tensor(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), dtype=torch.float32)[None] / 255 for p in photos]
    cost = listen_to_neighbours(disagreement(cams, grey, gx, gy, heights))
    Z = heights[cost.argmin(0)].astype(np.float32)
    Z = cv2.medianBlur(Z, 5)
    print("heights from", np.percentile(Z, 1).round(1), "to", np.percentile(Z, 99).round(1), "metres")
    colour = [torch.tensor(p, dtype=torch.float32).permute(2, 0, 1) for p in photos]
    cv2.imwrite(str(OUT / "map.jpg"), straight_from_above(cams, colour, gx, gy, Z, cell, x0, y0)[::-1])
    cv2.imwrite(str(OUT / "heights.png"), cv2.applyColorMap((255 * np.clip((Z - low) / (high - low), 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO)[::-1])
