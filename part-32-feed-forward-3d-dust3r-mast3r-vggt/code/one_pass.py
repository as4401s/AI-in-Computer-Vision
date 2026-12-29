"""one_pass.py : eight photos of a village go in, the whole village comes out, in one pass.

What it needs:   see village.py
What to expect:  about 20 seconds for the pass on a small computer, and a file with 3D points (village.ply).

  python one_pass.py       # eight photos
  python one_pass.py 16    # sixteen photos
"""
import sys
import time

import cv2
import numpy as np

from village import DATA, SIZE, base_da3, look, photos, places, pointmaps

if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    pictures = photos(count)
    net = base_da3()
    print("%.0f million parameters" % (sum(p.numel() for p in net.parameters()) / 1e6))

    start = time.time()
    answer = look(net, pictures)
    print("%d photos, one pass, %.0f seconds" % (count, time.time() - start))

    where = places(answer)
    middle = where.mean(0)
    far = np.linalg.norm(where - middle, axis=1)
    print("distance of every camera to the middle of the circle:", (far / far.mean()).round(2))

    points = pointmaps(answer).reshape(-1, 3)
    colour = np.stack([cv2.resize(p, SIZE, interpolation=cv2.INTER_AREA) for p in pictures])[..., ::-1].reshape(-1, 3)
    sure = answer["depth_conf"].ravel() > np.percentile(answer["depth_conf"], 40)      # keep the sure points
    rows = np.empty(sure.sum(), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    rows["p"], rows["c"] = points[sure] * [1, -1, -1], colour[sure]
    head = ("ply\nformat binary_little_endian 1.0\n" f"element vertex {len(rows)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    (DATA / "out").mkdir(exist_ok=True)
    (DATA / "out" / "village.ply").write_bytes(head.encode() + rows.tobytes())
    print(len(rows), "points in data/out/village.ply")
