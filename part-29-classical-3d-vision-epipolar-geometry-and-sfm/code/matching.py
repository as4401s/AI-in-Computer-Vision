"""Which points belong together? The classical way (SIFT) and the learned way (DISK and LightGlue) on the same photos.

What it needs:   numpy, opencv-python, torch, kornia (tested with 0.9.2). The weights (50 MB) are fetched once.
                 DISK and LightGlue have the licence Apache 2.0. SuperPoint has its own licence, only for research, so we do not run it
Try it:          python matching.py
What to expect:  about two minutes. On hard pairs of photos, LightGlue finds many more right pairs
"""
import cv2
import kornia.feature as KF
import numpy as np
import torch

from epipolar import degrees, depth_sensor, distance, movement, ransac, sift
from photos import DATA, K, between, desk, read

PAIRS = [(10, 13), (10, 15), (40, 43), (40, 45), (80, 85), (100, 105), (120, 125), (140, 145)]


class Glue:
    """DISK finds points and describes them, LightGlue finds the pairs."""
    def __init__(self, points=2048):
        self.points, self.disk, self.glue = points, KF.DISK.from_pretrained("depth").eval(), KF.LightGlue("disk").eval()

    @torch.inference_mode()
    def look(self, photo):
        x = torch.from_numpy(photo[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255
        f = self.disk(x, self.points, pad_if_not_divisible=True)[0]
        return {"keypoints": f.keypoints[None], "descriptors": f.descriptors[None], "image_size": torch.tensor([[photo.shape[1], photo.shape[0]]])}

    @torch.inference_mode()
    def __call__(self, a, b):
        a, b = self.look(a), self.look(b)
        out = self.glue({"image0": a, "image1": b})
        m = out["matches"][0].numpy()
        self.last = {"a": a["keypoints"][0].numpy(), "b": b["keypoints"][0].numpy(), "m": m, "stop": int(out["stop"]), "sure": out["scores"][0].numpy()}
        return self.last["a"][m[:, 0]], self.last["b"][m[:, 1]]


def true_lines(R, t):
    """The true fundamental matrix, from the true movement of the camera."""
    cross = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    return np.linalg.inv(K).T @ cross @ R @ np.linalg.inv(K)


if __name__ == "__main__":
    torch.manual_seed(0)
    photos, glue, keep = desk(), Glue(), {}
    print("right = closer than 3 pixels to the true epipolar line")
    for i, j in PAIRS:
        (a, b), (R, t) = (read(photos[i][0]), read(photos[j][0])), between(photos[i], photos[j])
        print(f"photos {i} and {j}: the camera turns by {degrees(np.eye(3), R):.0f} degrees and moves by {100 * np.linalg.norm(t):.0f} centimetres")
        for name, find in (("SIFT", sift), ("DISK + LightGlue", glue)):
            p, q = find(a, b)
            right = distance(true_lines(R, t), p, q) < 3
            F, good = ransac(p, q, 1000)
            _, turn, way, _ = movement(F, p[good], q[good])
            print(f"   {name:17s} {len(p):4d} pairs, {right.sum():4d} right ({100 * right.mean():3.0f} %)   after RANSAC: turn wrong by {degrees(turn, R):5.1f} degrees, "
                  f"direction by {degrees(way, t):5.1f}" + (f"   (stopped after layer {glue.last['stop']} of 9)" if find is glue else ""))
            keep[f"{name.split()[0]}_{i}_{j}"] = np.c_[p, q, right, good]
    np.savez(DATA / "results/matching.npz", **keep)

    print("photos 10 and 15 in 3D, with the pairs of LightGlue")
    (a, b), (R, t) = (read(photos[10][0]), read(photos[15][0])), between(photos[10], photos[15])
    p, q = glue(a, b)
    F, good = ransac(p, q)
    _, turn, way, X = movement(F, p[good], q[good])
    X = X * np.linalg.norm(t)                                             # the scale comes from the truth: photos do not know it
    z = depth_sensor(photos[10][0], X)
    ok = z > 0
    print(f"   {len(p)} pairs, RANSAC keeps {good.sum()}, so there are {good.sum()} points in the room")
    print(f"   compared with a depth sensor at {ok.sum()} points: {100 * np.median(np.abs(X[ok, 2] - z[ok])):.1f} centimetres away (median)")
    np.savez(DATA / "results/room.npz", X=X, p=p[good], q=q[good], turn=turn, way=way * np.linalg.norm(t), color=a[p[good][:, 1].astype(int), p[good][:, 0].astype(int), ::-1])
