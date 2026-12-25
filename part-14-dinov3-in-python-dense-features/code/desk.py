"""Photos with depth from a moving camera: the TUM RGB-D data set. Used by match_robot.py and probe_depth.py.

What it does : downloads recordings of real desks, and keeps two moments per second: photo, depth picture, and the place of the camera
What it needs: numpy, opencv-python. The recordings are large (0.4 to 2 GB), but only a small part is stored (about 100 to 200 MB each)
Data         : J. Sturm, N. Engelhard, F. Endres, W. Burgard and D. Cremers, 2012, licence CC BY 4.0
"""
import re
import tarfile
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from dense import DATA

PAGE = "https://cvg.cit.tum.de/rgbd/dataset/"
LENS = {"freiburg1": (517.3, 516.5, 318.6, 255.3), "freiburg2": (520.9, 521.0, 325.1, 249.7), "freiburg3": (535.4, 539.2, 320.1, 247.6)}   # focal length and centre, in pixels


def download(name):
    """Reads the packed recording as a stream, and stores only two moments per second."""
    folder = DATA / "tum" / name
    if (folder / "groundtruth.txt").exists():
        return folder
    for part in ("rgb", "depth"):
        (folder / part).mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=urllib.request.urlopen(f"{PAGE}{name[:9]}/rgbd_dataset_{name}.tgz"), mode="r|gz") as packed:
        for m in packed:
            part, file = Path(m.name).parent.name, Path(m.name).name
            if part in ("rgb", "depth") and re.fullmatch(r"[\d.]+\.png", file):
                rest = float(file[:-4]) % 0.5
                if rest < 0.036 or (part == "depth" and (rest < 0.07 or rest > 0.47)):
                    (folder / part / file).write_bytes(packed.extractfile(m).read())
            elif file == "groundtruth.txt":
                (folder / file).write_bytes(packed.extractfile(m).read())
    return folder


def moments(name):
    """A list of moments: photo (middle square), depth in metres, and the camera as a 4 x 4 matrix (camera to room)."""
    folder, out = download(name), []
    depths = sorted((float(p.stem), p) for p in (folder / "depth").glob("*.png"))
    times, poses = np.array([t for t, _ in depths]), np.loadtxt(folder / "groundtruth.txt")
    for p in sorted((folder / "rgb").glob("*.png")):
        t = float(p.stem)
        i, k = np.abs(times - t).argmin(), np.abs(poses[:, 0] - t).argmin()
        if abs(times[i] - t) > 0.03 or abs(poses[k, 0] - t) > 0.03:
            continue
        x, y, z, w = poses[k, 4:]
        camera = np.eye(4)
        camera[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
        camera[:3, 3] = poses[k, 1:4]
        depth = cv2.imread(str(depths[i][1]), cv2.IMREAD_UNCHANGED).astype(np.float32) / 5000
        out.append(dict(file=p.name, photo=cv2.imread(str(p))[:, 80:560], depth=depth[:, 80:560], camera=camera))
    fx, fy, cx, cy = LENS[name[:9]]
    return out, (fx, fy, cx - 80, cy)


if __name__ == "__main__":
    for name in ("freiburg1_desk", "freiburg1_plant", "freiburg1_room", "freiburg2_desk", "freiburg3_long_office_household"):
        m, _ = moments(name)
        print(f"{name:<32} {len(m)} moments, depth from {np.min([d['depth'][d['depth'] > 0].min() for d in m]):.1f} to {np.max([d['depth'].max() for d in m]):.1f} m")
