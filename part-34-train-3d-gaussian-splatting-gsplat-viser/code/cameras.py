"""cameras.py : photos, cameras and the first points for train.py. Two ways: the old one, and one pass of a network.

What it needs:   numpy, opencv-python, pycolmap. For the second way also torch and Depth Anything 3 (see data/README.md)
What to expect:  5 to 20 minutes, and a file data/out/NAME/start.npz

  python cameras.py office  ../data/office/*.png  96            # COLMAP, 96 sharp pictures
  python cameras.py village ../data/church.mp4   144 960        # from a film, 960 pixels wide
  python cameras.py office1 ../data/office/*.png  48 640 onepass
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"


def sharpness(picture):
    """A sharp picture has many strong edges."""
    return cv2.Laplacian(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()


def pictures(files):
    """All pictures, one after the other, from a film or from many files."""
    if files[0].endswith(".mp4"):
        video = cv2.VideoCapture(files[0])
        while True:
            good, picture = video.read()
            if not good:
                return
            yield picture
    else:
        for f in files:
            yield cv2.imread(f)


def choose(files, count):
    """Cuts the film into equal pieces, and takes the sharpest picture of every piece."""
    total = int(cv2.VideoCapture(files[0]).get(cv2.CAP_PROP_FRAME_COUNT)) if files[0].endswith(".mp4") else len(files)
    best, skip = [(-1, None, 0)] * count, 2 if total > 4 * count else 1
    for i, picture in enumerate(pictures(files)):
        piece = min(count - 1, i * count // total)
        if i % skip == 0 and (score := sharpness(picture)) > best[piece][0]:
            best[piece] = (score, picture, i)
    return [b[1] for b in best], [b[2] for b in best]


def colmap(photos, work):
    """The old way: find points, compare neighbours, adjust everything."""
    import pycolmap
    pycolmap.logging.minloglevel = 2
    (work / "photos").mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(photos):
        cv2.imwrite(str(work / "photos" / f"{i:03d}.jpg"), p, [1, 97])
    data = work / "all.db"
    data.unlink(missing_ok=True)
    pycolmap.extract_features(data, work / "photos", camera_mode=pycolmap.CameraMode.SINGLE)
    pairs = pycolmap.SequentialPairingOptions()
    pairs.overlap, pairs.quadratic_overlap = 8, True
    pycolmap.match_sequential(data, pairing_options=pairs)
    models = pycolmap.incremental_mapping(data, work / "photos", work)
    return max(models.values(), key=lambda m: m.num_reg_images())


def from_colmap(model, photos, width):
    """COLMAP's answer: straight photos, 4 x 4 camera tables, the lens, and the points that three photos agree on."""
    lens = list(model.cameras.values())[0]
    focal, cx, cy, bend = lens.params
    small, K = width / lens.width, np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.]])
    flat = K.copy()                                                   # straight photos have black corners, so we zoom in a little
    white = np.full((lens.height, lens.width), 255, np.uint8)
    while cv2.undistort(white, K, np.array([bend, 0, 0, 0.]), None, flat).min() < 255:
        flat[0, 0] = flat[1, 1] = flat[0, 0] * 1.002
    size, images = (width, round(lens.height * small)), sorted((i for i in model.images.values() if i.has_pose), key=lambda i: i.name)
    views, straight = np.tile(np.eye(4), (len(images), 1, 1)), []
    for view, image in zip(views, images):
        view[:3] = image.cam_from_world().matrix()
        photo = cv2.undistort(photos[int(image.name[:3])], K, np.array([bend, 0, 0, 0.]), None, flat)
        straight.append(cv2.resize(photo, size, interpolation=cv2.INTER_AREA)[..., ::-1])
    good = [p for p in model.points3D.values() if p.error < 2 and p.track.length() > 2]
    K = flat.copy()
    K[:2] *= small
    return dict(photos=np.array(straight), views=views, K=K, points=np.array([p.xyz for p in good]), colours=np.array([p.color for p in good]))


def from_one_pass(photos, width, every=6):
    """One pass of Depth Anything 3 Base (part 32): cameras and points together, without COLMAP."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "part-32-feed-forward-3d-dust3r-mast3r-vggt" / "code"))
    from village import base_da3
    h, w = photos[0].shape[:2]
    wide = 504 if len(photos) < 25 else 392                              # many photos need much memory, so we make them smaller
    small = (wide, round(wide * h / w / 14) * 14)                        # the network wants squares of 14 pixels
    x = np.array([cv2.resize(p, small, interpolation=cv2.INTER_AREA)[..., ::-1] for p in photos]) / 255.
    x = torch.tensor(((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(0, 3, 1, 2)).float()[None]
    with torch.inference_mode():
        answer = {k: v[0].float().numpy() for k, v in base_da3()(x, None, None, [], False, False, "first").items()
                  if k in ("depth", "depth_conf", "extrinsics", "intrinsics")}
    size = (width, round(h * width / w))
    views = np.tile(np.eye(4), (len(photos), 1, 1))
    views[:, :3] = answer["extrinsics"][:, :3]
    K = answer["intrinsics"].mean(0) * [[size[0] / small[0]], [size[1] / small[1]], [1]]
    v, u = np.mgrid[0:small[1]:every, 0:small[0]:every]
    points, colours = [], []
    for photo, depth, sure, E, I in zip(photos, answer["depth"], answer["depth_conf"], answer["extrinsics"], answer["intrinsics"]):
        d, good = depth[v, u], sure[v, u] > np.percentile(sure, 40)
        here = np.stack([(u - I[0, 2]) / I[0, 0] * d, (v - I[1, 2]) / I[1, 1] * d, d], -1)
        points.append(((here - E[:3, 3]) @ E[:3, :3])[good])
        colours.append(cv2.resize(photo, small, interpolation=cv2.INTER_AREA)[v, u, ::-1][good])
    return dict(photos=np.array([cv2.resize(p, size, interpolation=cv2.INTER_AREA)[..., ::-1] for p in photos]),
                views=views, K=K, points=np.concatenate(points), colours=np.concatenate(colours))


if __name__ == "__main__":
    name, rest = sys.argv[1], sys.argv[2:]
    files = sorted(f for f in rest if f.endswith((".jpg", ".png", ".mp4")))
    numbers = [int(r) for r in rest if r.isdigit()]
    count, width = numbers[0], numbers[1] if len(numbers) > 1 else 640
    work = DATA / "out" / name
    work.mkdir(parents=True, exist_ok=True)
    start = time.time()
    photos, which = choose(files, count)
    print("%d sharp photos chosen, %.0f seconds" % (len(photos), time.time() - start), flush=True)
    start = time.time()
    answer = from_one_pass(photos, width) if "onepass" in rest else from_colmap(colmap(photos, work), photos, width)
    np.savez(work / "start.npz", which=which if len(answer["views"]) == count else [], **answer)
    print("%d cameras and %d points, %.1f minutes" % (len(answer["views"]), len(answer["points"]), (time.time() - start) / 60))
