"""one_photo.py : one flat photo in, a depth picture and a 3D point cloud out.

  python one_photo.py                 # the photo of the desk
  python one_photo.py my_photo.jpg 60 # your own photo, and how wide your lens sees, in degrees

You get depth.png and points.ply in the folder data/out. Open points.ply in any 3D viewer.
"""
import sys

import cv2
import numpy as np

from depth_model import Depth
from photos import CX, CY, DATA, FX, FY, colours, laser, photo


def unproject(depth, fx, fy, cx, cy):
    """Every pixel goes back into the room."""
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    x = (u - cx) * depth / fx
    y = (v - cy) * depth / fy
    return np.stack([x, y, depth], axis=-1)


def save_ply(path, points, colour):
    """A simple file for 3D points with a colour. y and z are turned, so that up is up."""
    rows = np.empty(len(points), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    rows["p"], rows["c"] = points * [1, -1, -1], colour
    head = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    path.write_bytes(head.encode() + rows.tobytes())


if __name__ == "__main__":
    out = DATA / "out"
    out.mkdir(exist_ok=True)
    if len(sys.argv) > 1:
        picture = cv2.imread(sys.argv[1])[..., ::-1].copy()
        h, w = picture.shape[:2]
        angle = float(sys.argv[2]) if len(sys.argv) > 2 else 60
        fx = fy = w / 2 / np.tan(np.radians(angle / 2))
        cx, cy = w / 2, h / 2
    else:
        picture, (fx, fy, cx, cy) = photo("desk"), (FX, FY, CX, CY)

    relative = Depth("relative")(picture)
    cv2.imwrite(str(out / "depth.png"), colours(relative))

    metres = Depth("metric")(picture)
    points = unproject(metres, fx, fy, cx, cy)
    save_ply(out / "points.ply", points[::2, ::2].reshape(-1, 3), picture[::2, ::2].reshape(-1, 3))
    print("nearest point %.1f m, farthest point %.1f m" % (metres.min(), metres.max()))

    if len(sys.argv) == 1:
        depth = laser("desk")
        for what, (u, v) in {"chair": (520, 640), "toy": (187, 410), "flowers": (890, 130)}.items():
            x, y, z = points[v, u]
            print(f"{what:8s} network {z:.2f} m   laser {depth[v, u]:.2f} m")
