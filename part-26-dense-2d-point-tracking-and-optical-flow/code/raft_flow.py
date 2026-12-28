"""RAFT: where does every pixel of the picture go? (Teed and Deng, 2020)

What it needs:   torch, torchvision, opencv-python; 21 MB of weights (torchvision, BSD licence)
What to expect:  the flow of the wet street and of the road, with 1, 2, 4, 8, 12 and 24 rounds: how much does the answer still change?
                 And how much time it takes. The pictures with colours are in data/results

The colours: the direction gives the colour, and the speed gives the strength. White or black means: nothing moves here.
"""
import sys
import time

import cv2
import numpy as np
import torch
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

from clips import DATA, frames

torch.set_grad_enabled(False)


class Raft:
    def __init__(self):
        self.model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).eval()

    def ready(self, picture):
        """Blue-green-red from 0 to 255 -> red-green-blue from -1 to 1. Both sides must be a multiple of 8."""
        h, w = picture.shape[0] // 8 * 8, picture.shape[1] // 8 * 8
        return torch.tensor(picture[:h, :w, ::-1].copy()).permute(2, 0, 1)[None].float() / 127.5 - 1

    def __call__(self, old, new, rounds=12, all_rounds=False):
        """One arrow (right, down) for every pixel of `old`."""
        out = self.model(self.ready(old), self.ready(new), num_flow_updates=rounds)
        out = [f[0].permute(1, 2, 0).numpy() for f in out]
        return out if all_rounds else out[-1]


def colours(flow, top=None):
    """Direction -> colour, speed -> strength."""
    speed, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    top = top or np.percentile(speed, 99)
    hsv = np.zeros((*flow.shape[:2], 3), np.uint8)
    hsv[..., 0], hsv[..., 1], hsv[..., 2] = angle * 90 / np.pi, 230, np.clip(speed / top, 0, 1) * 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


if __name__ == "__main__":
    raft = Raft()
    print(f"RAFT has {sum(p.numel() for p in raft.model.parameters()) / 1e6:.1f} million parameters")
    for name, start in (("street", 6.), ("road", 7.)):
        old, new = frames(name, start, start + .4, 10, 640)[:2]
        clock = time.perf_counter()
        out = raft(old, new, 24, all_rounds=True)
        clock = time.perf_counter() - clock
        speed = np.linalg.norm(out[-1], axis=2)
        print(f"{name}: 640 x 360, 24 rounds in {clock:.1f} seconds, the fastest pixels move {np.percentile(speed, 99):.0f} pixels")
        for r in (1, 2, 4, 8, 12, 24):
            print(f"   after round {r:2d}: {np.linalg.norm(out[r - 1] - out[-1], axis=2).mean():5.2f} pixels away from the last answer")
        cv2.imwrite(str(DATA / f"results/raft_{name}.jpg"), np.vstack([old[:360 // 8 * 8], colours(out[-1])]))
