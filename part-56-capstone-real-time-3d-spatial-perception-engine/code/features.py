"""features.py : blobs that understand. DINOv3 turns every small square of a photo into a list of 384 numbers (part 13 and 14).
Every blob collects the lists of all photos that see it. Then we can ask: what else in this hall looks like this?

What it needs:   numpy, torch, timm, opencv-python, and FOLDER/blobs.npz. DINOv3 ViT-S/16 is downloaded at the first start (85 MB),
                 DINOv3 License of Meta: https://ai.meta.com/resources/models-and-libraries/dinov3-license
What to expect:  about three minutes for 48 photos, and a file features.npz

  python features.py ../data/table1
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


@torch.inference_mode()
def lists(files):
    """One list of 384 numbers for every square of 16 x 16 pixels."""
    import timm
    net = timm.create_model("vit_small_patch16_dinov3.lvd1689m", pretrained=True, dynamic_img_size=True).eval()
    for file in files:
        x = cv2.resize(cv2.imread(str(file))[..., ::-1], (960, 544), interpolation=cv2.INTER_AREA) / 255.
        x = torch.tensor(((x - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)).float()[None]
        y = net.forward_features(x)[0, net.num_prefix_tokens:].view(34, 60, -1)
        yield torch.nn.functional.normalize(y, dim=-1).numpy()


if __name__ == "__main__":
    from splats import exact_depth
    folder = Path(sys.argv[1])
    z = np.load(folder / "blobs.npz")
    depth, _ = exact_depth(z)
    h, w = depth.shape[1:]
    total, seen = np.zeros((len(z["means"]), 384), np.float32), np.zeros(len(z["means"]), np.float32)
    for i, grid in enumerate(lists(sorted(folder.glob("*.jpg")))):
        view = z["views"][i]
        cam = z["means"] @ view[:3, :3].T + view[:3, 3]
        far = np.maximum(cam[:, 2], 1e-6)
        u, v = cam[:, 0] / far * z["K"][0, 0] + z["K"][0, 2], cam[:, 1] / far * z["K"][1, 1] + z["K"][1, 2]
        ok = np.flatnonzero((cam[:, 2] > 0) & (u >= 0) & (v >= 0) & (u < w) & (v < h))
        ok = ok[np.abs(depth[i, v[ok].astype(int), u[ok].astype(int)] - far[ok]) < .02 * far[ok]]
        a, b = (u[ok] / w * 60 - .5).clip(0, 58.999), (v[ok] / h * 34 - .5).clip(0, 32.999)
        x0, y0 = a.astype(int), b.astype(int)
        fx, fy = (a - x0)[:, None].astype(np.float32), (b - y0)[:, None].astype(np.float32)
        total[ok] += ((1 - fx) * (1 - fy) * grid[y0, x0] + fx * (1 - fy) * grid[y0, x0 + 1]                # between four squares, a bit of each
                      + (1 - fx) * fy * grid[y0 + 1, x0] + fx * fy * grid[y0 + 1, x0 + 1])
        seen[ok] += 1
        print(f"photo {i + 1} of {len(depth)}", end="\r", flush=True)
    good = seen > 1
    total[good] /= np.linalg.norm(total[good], axis=1, keepdims=True)
    name = np.load(folder / "names.npz")["name"]
    things = json.load(open(folder / "things.json"))
    mean = np.array([total[good & (name == k)].mean(0) for k in range(len(things))])
    mean -= total[good].mean(0)                                                  # what all of them share says nothing
    mean /= np.linalg.norm(mean, axis=1, keepdims=True)
    for k, t in enumerate(things):
        order = np.argsort(-(mean @ mean[k]))[1:3]
        print(f"{t['name']:16s} looks most like: " + ", ".join(f"{things[j]['name']} {mean[j] @ mean[k]:.2f}" for j in order))
    x = total[good] - total[good].mean(0)
    _, _, axes = np.linalg.svd(x[np.random.default_rng(0).choice(len(x), 20000)], full_matrices=False)
    colour = np.zeros((len(total), 3), np.float32)
    colour[good] = x @ axes[:3].T                                                # the three most important directions become red, green and blue (PCA, part 14)
    lo, hi = np.percentile(colour[good], [2, 98], axis=0)
    np.savez_compressed(folder / "features.npz", colour=((colour - lo) / (hi - lo)).clip(0, 1), same=mean @ mean.T, seen=seen.astype(np.uint8))
