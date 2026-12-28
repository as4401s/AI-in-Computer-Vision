"""What is the person doing? Two networks watch a window of about 2 seconds, and the window moves over the film.

What it needs:   torch, torchvision, opencv-python. SlowFast (our own slowfast.py) and Video Swin, tiny (torchvision, BSD 3-Clause).
                 Both have learned the 400 actions of Kinetics-400
What to expect:  the three best guesses for every film, and how sure the networks are in every window (data/results/actions.json)
Why not VideoMAE: its weights have the licence CC BY-NC 4.0 (December 2026): no commercial use. See videomae_tool.py
"""
import json
import pathlib
import sys

import numpy as np
import torch
from torchvision.models.video import Swin3D_T_Weights, swin3d_t

from clips import CLIPS, frames
from slowfast import load, prepare

RESULTS = pathlib.Path(__file__).resolve().parent.parent / "data/results"
PER_SECOND, WINDOW, STEP = 15, 32, 8                                      # 32 pictures at 15 per second: a window of about 2 seconds


@torch.inference_mode()
def watch(film, slowfast, swin, turn):
    """How sure [window, 400] for both networks, for windows that move on by STEP pictures."""
    out = {"SlowFast": [], "Video Swin": []}
    for start in range(0, max(1, len(film) - WINDOW + 1), STEP):
        window = film[start:start + WINDOW]
        out["SlowFast"].append(slowfast(*prepare(window)).softmax(1)[0].numpy())
        pictures = torch.from_numpy(np.stack(window)[..., ::-1].copy()).permute(0, 3, 1, 2)
        out["Video Swin"].append(swin(turn(pictures)[None]).softmax(1)[0].numpy())
    return {name: np.array(v) for name, v in out.items()}


if __name__ == "__main__":
    slowfast, names = load()
    weights = Swin3D_T_Weights.DEFAULT
    swin, turn, names2 = swin3d_t(weights=weights).eval(), weights.transforms(), weights.meta["categories"]
    order = [names2.index(n) if n in names2 else -1 for n in names]       # both networks know the same 400 actions, in their own order
    record = {}
    for clip in sys.argv[1:] or CLIPS:
        if clip == "hand":
            continue
        sure = watch(frames(clip, per_second=PER_SECOND)[:15 * PER_SECOND], slowfast, swin, turn)
        print(clip, flush=True)
        record[clip] = {}
        for net, S in sure.items():
            N, mean = names if net == "SlowFast" else names2, S.mean(0)
            best = mean.argsort()[::-1][:3]
            print(f"   {net:10s} " + ", ".join(f"{N[i]} {100 * mean[i]:.0f} %" for i in best), flush=True)
            record[clip][net] = dict(best=[[N[i], round(float(mean[i]), 3)] for i in best],
                                     windows=[[[N[i], round(float(s[i]), 3)] for i in s.argsort()[::-1][:3]] for s in S])
    (RESULTS / "actions.json").write_text(json.dumps(record))
