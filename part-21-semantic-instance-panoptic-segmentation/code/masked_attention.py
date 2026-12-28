"""Masked attention inside the network: where does one query look, with and without its own mask?

What it needs:   the same as street.py
What to expect:  the mask of one query after every layer, and how much of its attention falls on its thing
"""
import cv2
import numpy as np
import torch

from street import DATA, OUT, oneformer, tensor

torch.set_grad_enabled(False)


def by_hand(scores, allowed):
    """Attention for one query and four places. A place outside of the mask gets minus infinity."""
    scores = np.where(allowed, scores, -np.inf)
    e = np.exp(scores)
    return e / e.sum()


if __name__ == "__main__":
    print("without a mask:", by_hand(np.array([2., 1., 2., 0.]), np.array([1, 1, 1, 1])).round(2))
    print("with a mask:   ", by_hand(np.array([2., 1., 2., 0.]), np.array([1, 1, 0, 0])).round(2))

    photo = cv2.imread(str(DATA / "street.jpg"))[..., ::-1].copy()
    seen = []                                                    # what goes into every cross-attention
    make = torch.nn.MultiheadAttention.forward

    def spy(self, *a, **k):
        if k.get("attn_mask") is not None:                       # only the masked ones
            free = make(self, **{**k, "attn_mask": None, "need_weights": True})[1]     # the same attention, but without the mask
            seen.append((free[0], make(self, **k)[1][0]))
        return make(self, *a, **k)

    torch.nn.MultiheadAttention.forward = spy
    net, out = oneformer(photo)
    torch.nn.MultiheadAttention.forward = make

    steps = [*out.transformer_decoder_auxiliary_predictions,
             {"class_queries_logits": out.class_queries_logits, "masks_queries_logits": out.masks_queries_logits}]
    masks = torch.stack([s["masks_queries_logits"][0] for s in steps]).sigmoid()        # layers, queries, height, width
    best = out.class_queries_logits[0].softmax(-1)[:, :-1].max(-1)
    owner = (best.values[:, None, None] * masks[-1]).argmax(0)
    keep = {}
    for thing, (x, y) in {"woman": (745, 380), "man": (840, 350), "car": (400, 380), "road": (500, 680)}.items():
        q = int(owner[y // 4, x // 4])
        name = net.config.id2label[int(best.indices[q])].split(",")[0]
        final = masks[-1, q] > .5
        size = [100 * float(((m[q] > .5) & final).sum() / ((m[q] > .5) | final).sum()) for m in masks]
        print(f"{thing}: query {q}, {name}. Overlap with the final mask, step 0 to {len(steps) - 1}:")
        print("   " + "  ".join(f"{s:.0f} %" for s in size))
        share = []
        for layer, (free, masked) in enumerate(seen[-(len(steps) - 1):]):
            h = {768: 24, 3072: 48, 12288: 96}[free.shape[-1]]
            small = torch.nn.functional.interpolate(final[None, None].float(), (h, h * 4 // 3), mode="area")[0, 0] > .3
            share.append([100 * float(a[q].reshape(h, -1)[small].sum()) for a in (free, masked)])
            keep[f"{thing}_free_{layer}"], keep[f"{thing}_masked_{layer}"] = (a[q].reshape(h, -1).numpy() for a in (free, masked))
        print("   attention on the thing, without the mask: " + "  ".join(f"{s[0]:.0f} %" for s in share))
        print("   attention on the thing, with the mask:    " + "  ".join(f"{s[1]:.0f} %" for s in share))
        keep[thing] = masks[:, q].half().numpy()
    np.savez_compressed(OUT / "masked_attention.npz", **keep)
