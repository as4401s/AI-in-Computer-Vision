"""nearest.py : did the network invent the butterfly, or did it learn a photo by heart?

We paint eight butterflies for one sentence. For every one, we look for the nearest photo of the training, also mirrored.
Then we compare: how far is the nearest photo, and how far are two different real butterflies from each other?

What it needs:   torch, pillow, data/pictures.tar.gz, data/text.npz, data/out/vae_full.pt and data/out/dit.pt
What to expect:  some seconds; data/out/nearest.jpg (above: painted, below: the nearest photo, one pair of rows for every sentence)
"""
import sys

import torch
import torch.nn.functional as F

from paint import load, picture
from pictures import load as load_pictures, sheet, to_net


def small(x):
    """32 x 32 pixels are enough to compare two butterflies, and every value is between 0 and 255."""
    return F.avg_pool2d((x.clamp(-1, 1) + 1) * 127.5, 4).flatten(1)


if __name__ == "__main__":
    sentences = sys.argv[1:] or ["a red butterfly", "a blue and black butterfly", "an orange butterfly"]
    x, text = load_pictures()
    ours = [i for i, s in enumerate(text) if "butterfly" in s]
    photos, text = to_net(x[ours]), [text[i] for i in ours]
    known, net, rows = small(photos), load(), []
    far = torch.cdist(known, known, p=1) / known.shape[1]
    far.fill_diagonal_(1e9)
    print(f"two real butterflies: the nearest other photo is {far.min(1).values.median():.1f} away (in the middle)")
    for s in sentences:
        new = picture(*net, [s] * 8, seed=1)
        d = torch.stack([torch.cdist(small(q), known, p=1) for q in (new, new.flip(3))]) / known.shape[1]
        best = d.permute(1, 0, 2).flatten(1).argmin(1)                          # over all photos, normal and mirrored
        turned, k = best >= len(photos), best % len(photos)
        near = photos[k].clone()
        near[turned] = near[turned].flip(3)
        way = d.amin(0).amin(1)
        same = torch.cdist(small(new), small(new), p=1).sum() / known.shape[1] / 56
        print(f"{s:32s} {text.count(s):3d} photos in the training   nearest photo {way.median():5.1f} away   the eight new ones {same:5.1f} from each other")
        rows += [new, near]
    sheet(torch.cat(rows), 8, "nearest.jpg")
    print("saved: data/out/nearest.jpg")
