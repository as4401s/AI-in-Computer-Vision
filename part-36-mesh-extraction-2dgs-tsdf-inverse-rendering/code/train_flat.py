"""train_flat.py : presses the blobs of part 34 flat, like coins (the idea of 2DGS), and draws depth pictures.

What it needs:   numpy, torch, and the finished office of part 34 (run cameras.py and train.py office there first)
What to expect:  20 to 40 minutes. The mistake between the two normals gets smaller. At the end there are depth
                 pictures of the thick blobs and of the flat blobs, for mesh_of_blobs.py

2DGS uses a special rasteriser for coins. We keep our small one, and use two rules: the smallest size goes to zero,
and the normal of the coins must agree with the normal of the depth picture. The depth is the place where the ray
hits the coin, not the middle of the blob.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

PART34 = next(Path(__file__).resolve().parents[2].glob("part-34*"))
sys.path.insert(0, str(PART34 / "code"))
from small_raster import rasterization, turn_matrices
from train import SPEED, psnr, similar

OUT = Path(__file__).resolve().parents[1] / "data" / "out"
STEPS = 1500


def look(blobs, view, K, w, h, flat=True):
    """Draws colour, depth and normals. Every blob carries four more numbers: its normal and its distance."""
    R, t = view[:3, :3], view[:3, 3]
    place = blobs["means"] @ R.T + t                                      # in front of this camera
    if flat:
        thin = blobs["scales"].argmin(1)                                  # the thin side of the coin is its normal
        normal = turn_matrices(blobs["quats"])[torch.arange(len(thin)), :, thin] @ R.T
        normal = normal * -torch.sign((normal * place).sum(1, keepdim=True)).detach()       # it looks to the camera
        extra = torch.cat([normal, (normal * place).sum(1, keepdim=True)], 1)
    else:
        extra = place[:, 2:]
    picture, solid, _ = rasterization(blobs["means"], blobs["quats"], blobs["scales"].exp(), blobs["opacities"].sigmoid(),
                                      torch.cat([blobs["colors"].clamp(min=0), extra], 1), view[None], K[None], w, h)
    picture, solid = picture[0], solid[0]
    v, u = torch.meshgrid(torch.arange(h) + .5, torch.arange(w) + .5, indexing="ij")
    ray = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    if not flat:
        return picture[..., :3], picture[..., 3] / solid[..., 0].clamp(min=1e-3), None, solid[..., 0], ray
    normal = picture[..., 3:6]
    depth = picture[..., 6] / (normal * ray).sum(-1).clamp(max=-1e-3)     # distance / (normal . ray) = where the ray hits
    return picture[..., :3], depth, normal, solid[..., 0], ray


def normal_of_depth(depth, ray):
    """Neighbouring pixels are neighbouring places. Two short steps on the surface give the normal."""
    place = depth[..., None] * ray
    right, down = place[1:-1, 2:] - place[1:-1, :-2], place[2:, 1:-1] - place[:-2, 1:-1]
    return normalize(torch.linalg.cross(down, right), dim=-1)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    home = PART34 / "data" / "out" / "office"
    z = np.load(home / "start.npz")
    photos, views, K = z["photos"], torch.tensor(z["views"]).float(), torch.tensor(z["K"]).float()
    count, h, w = photos.shape[:3]
    hidden = list(range(4, count, 8))
    learn = [i for i in range(count) if i not in hidden]
    photo = lambda i: torch.tensor(photos[i]).float() / 255
    blobs = {k: torch.tensor(v) for k, v in np.load(home / "blobs" / "07000.npz").items()}

    def save(name, flat):
        """Colour, depth and normal pictures for all cameras."""
        with torch.no_grad():
            all_depth, all_colour, all_normal, score = [], [], [], []
            for i in range(count):
                colour, depth, normal, solid, _ = look(blobs, views[i], K, w, h, flat)
                all_depth.append(torch.where(solid > .6, depth, 0).clamp(0, 1e3).numpy().astype(np.float32))
                all_colour.append((colour.clamp(0, 1).numpy() * 255).astype(np.uint8))
                if flat:
                    all_normal.append((normalize(normal, dim=-1).numpy() * 127).astype(np.int8))
                if i in hidden:
                    score.append(psnr(colour, photo(i)))
        np.savez_compressed(OUT / f"depth_{name}.npz", depth=all_depth, colour=all_colour, normal=all_normal or [], views=views.numpy(), K=K.numpy())
        print("%s blobs: hidden photos PSNR %.1f" % (name, np.mean(score)), flush=True)

    save("thick", False)
    blobs = {k: v.requires_grad_() for k, v in blobs.items()}
    size = float((torch.linalg.inv(views)[:, :3, 3].std(0)).norm())
    speed = {**SPEED, "means": SPEED["means"] * size * .3}
    tune = torch.optim.Adam([dict(params=[blobs[k]], lr=speed[k]) for k in blobs], eps=1e-15)
    start, shown = time.time(), []
    for step in range(STEPS + 1):
        i = int(np.random.choice(learn))
        colour, depth, normal, solid, ray = look(blobs, views[i], K, w, h)
        truth = photo(i)
        colours_right = .8 * (colour - truth).abs().mean() + .2 * (1 - similar(colour, truth))
        thin = blobs["scales"].exp().min(1).values.mean() / size                             # rule 1: the smallest size goes to zero
        agree = 1 - (normalize(normal, dim=-1)[1:-1, 1:-1] * normal_of_depth(depth, ray)).sum(-1)      # rule 2: the normals agree
        agree = (agree * (solid[1:-1, 1:-1] > .6)).mean()
        loss = colours_right + 100 * thin + .1 * min(1, step / 300) * agree
        tune.zero_grad()
        loss.backward()
        tune.step()
        shown.append((thin.item() * 1e3, agree.item()))
        if step % 250 == 0:
            a, b = np.mean(shown[-100:], 0)
            print("step %4d   %4.0f s   smallest size %.3f   mistake between the normals %.3f" % (step, time.time() - start, a, b), flush=True)
    blobs = {k: v.detach() for k, v in blobs.items()}
    np.savez(OUT / "flat.npz", **{k: v.numpy() for k, v in blobs.items()})
    save("flat", True)
