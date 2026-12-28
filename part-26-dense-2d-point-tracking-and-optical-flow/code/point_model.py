"""BootsTAPIR: follow any point through a whole film, also while it is hidden (Doersch and others, 2024)

What it needs:   torch, dm-tree, einshape; 219 MB of weights and three files of code from Google DeepMind (both Apache 2.0)
What to expect:  a class. In: a film and points (which picture, x, y). Out: the place of every point in every picture,
                 and whether we can see it there

The network looks at the film in 256 x 256 pixels. For every point it asks all places in all pictures first,
and then it makes the answer better in a few rounds, with all pictures together.
"""
import sys

import cv2
import numpy as np
import torch

from clips import DATA, fetch

CODE = "https://raw.githubusercontent.com/google-deepmind/tapnet/main/tapnet/torch/"
WEIGHTS = "https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt"
SIDE = 256


class Points:
    def __init__(self):
        home = DATA / "clips/tapnet_code"
        for file in ("tapir_model.py", "nets.py", "utils.py"):
            fetch(CODE + file, home / "tapnet/torch" / file)
        sys.path.insert(0, str(home))
        from tapnet.torch import tapir_model
        self.model = tapir_model.TAPIR(pyramid_level=1)
        self.model.load_state_dict(torch.load(fetch(WEIGHTS, DATA / "clips/bootstapir.pt"), weights_only=True,
                                              map_location="cpu"))
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, film, points, together=64):
        """film: pictures (red, green, blue). points: rows of [picture, x, y] in pixels of the film.
        Gives back the places [point, picture, x or y] and visible [point, picture]."""
        h, w = film[0].shape[:2]
        small = np.stack([cv2.resize(p, (SIDE, SIDE), interpolation=cv2.INTER_AREA) for p in film])
        x = torch.tensor(small)[None].float() / 127.5 - 1
        q = np.asarray(points, float)[:, [0, 2, 1]] * [1, SIDE / h, SIDE / w]               # the model wants [picture, y, x]
        out = self.model(x, torch.tensor(q)[None].float(), query_chunk_size=together)
        places = out["tracks"][0].numpy() * [w / SIDE, h / SIDE]
        seen = (1 - torch.sigmoid(out["occlusion"][0])) * (1 - torch.sigmoid(out["expected_dist"][0]))
        return places, (seen > .5).numpy()


if __name__ == "__main__":
    model = Points()
    print(f"BootsTAPIR has {sum(p.numel() for p in model.model.parameters()) / 1e6:.0f} million parameters")
