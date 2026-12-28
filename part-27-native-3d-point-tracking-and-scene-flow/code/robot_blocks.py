"""The robot film in 3D: how does the block move in the room, and does it keep its shape?

What it needs:   torch, transformers, opencv-python; clips.py of part 26 (TAP-Vid RGB-Stacking, CC BY 4.0)
What to expect:  the places in the picture are known here (they come with the dataset). The depth comes from
                 Depth Anything V2, small, one picture after the other. The distances between two points of the same block
                 should stay the same. How much do they jump, before and after "as rigid as possible"?
                 Nobody knows the true metres in this film, so we only look at the jumping
"""
import pathlib
import sys

import numpy as np
import torch

from real_desk import network_depth
from rigidity import refine, together

HERE = pathlib.Path(__file__).resolve().parent
sys.path.append(str(next(HERE.parent.parent.glob("part-26*")) / "code"))
from clips import robot                                                                 # noqa: E402

FILM, PICTURES, FOCAL = 3, 210, 230.                                                     # the lens is not known: we take a usual one
BLOCKS = {"red": [2, 8, 10, 14, 15], "green": [1, 4, 5, 11, 12, 13]}

if __name__ == "__main__":
    film, truth, hidden = robot(FILM)
    truth, hidden = truth[:, :PICTURES] * 256, hidden[:, :PICTURES]
    maps = network_depth([p[..., ::-1] for p in film[:PICTURES]])                        # 640 x 480, for a film of 256 x 256
    x = np.clip(truth[..., 0] * 640 / 256, 0, 639).astype(int)
    y = np.clip(truth[..., 1] * 480 / 256, 0, 479).astype(int)
    depth = maps[np.arange(PICTURES)[None], y, x]
    P = np.stack([(truth[..., 0] - 128) / FOCAL * depth, (truth[..., 1] - 128) / FOCAL * depth, depth], -1)
    out = {}
    for name, who in BLOCKS.items():
        ok = ~hidden[who].any(0)                                                         # pictures in which we see all points
        X = torch.tensor(P[who][:, ok].transpose(1, 0, 2)).double()
        d = torch.cdist(X, X)
        better = refine(X, torch.ones(len(who), len(who)).double(), smooth=0.)
        e = torch.cdist(better, better)
        jump = lambda q: 100 * float((q - q.median(0).values).abs()[:, d[0] > 0].median())
        print(f"{name}: {len(who)} points, {ok.sum()} pictures; a distance is usually {jump(d):.1f} cm away from its middle, then {jump(e):.1f} cm")
        out[name] = better.numpy()
    np.savez_compressed(HERE.parent / "data/results/robot3d.npz", raw=P, hidden=hidden, **out)
