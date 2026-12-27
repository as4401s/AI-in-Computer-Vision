"""RF-DETR Nano: find objects in a photo, and follow the shapes through the network.

What it needs:   rfdetr (tested with version 1.14.1), torch, opencv-python
What to expect:  the objects of three photos, the shapes, the parameters, and the time for one photo
                 python rf_detr.py my_photo.jpg     find objects in your own photo
"""
import os
import sys
import time
import warnings
import numpy as np
import torch
from detr_tools import photo

os.environ.setdefault("RF_DETR_LOG_LEVEL", "ERROR")
warnings.filterwarnings("ignore")
from rfdetr import RFDETRNano
from rfdetr.assets.coco_classes import COCO_CLASSES


def find(model, image, threshold=0.5):
    """All objects as (name, score, box), the surest one first. image: height x width x 3 (blue, green, red)."""
    found = model.predict(image[:, :, ::-1].copy(), threshold=threshold)
    rows = zip(found.class_id, found.confidence, found.xyxy)
    return sorted([(COCO_CLASSES[int(c)], round(float(s), 2), [round(float(v)) for v in b]) for c, s, b in rows], key=lambda r: -r[1])


def shapes(net, size=384):
    """The shape after every important part of the network."""
    out = []
    say = lambda text: lambda m, a, o: out.append((text, list((o[-1] if isinstance(o, (list, tuple)) else o).shape)))
    b, t = net.backbone[0], net.transformer
    hooks = [b.encoder.encoder.embeddings.patch_embeddings.register_forward_hook(say("patches of 16 x 16")),
             b.encoder.encoder.embeddings.register_forward_hook(say("in 4 windows, + 1 extra token")),
             b.encoder.register_forward_hook(lambda m, a, o: out.append((f"{len(o)} maps from the backbone", list(o[0].shape)))),
             b.projector.register_forward_hook(lambda m, a, o: out.append(("projector: one map", list(o[0].shape)))),
             t.enc_out_class_embed[0].register_forward_hook(lambda m, a, o: out.append(("a score for every place", list(o.shape))) if o.shape[1] == 576 else None),
             t.decoder.layers[0].register_forward_hook(say("300 queries, decoder layer 1")),
             t.decoder.layers[1].register_forward_hook(say("300 queries, decoder layer 2"))]
    with torch.no_grad():
        result = net(torch.zeros(1, 3, size, size))
    for h in hooks:
        h.remove()
    return [("photo", [1, 3, size, size])] + out + [("names", list(result["pred_logits"].shape)), ("boxes", list(result["pred_boxes"].shape))]


if __name__ == "__main__":
    model = RFDETRNano()                                       # Apache 2.0, the weights are downloaded once (about 350 MB)
    net = model.model.model.eval()
    files = sys.argv[1:] or ["bottles.jpg", "zebras.jpg", "street.jpg"]
    for name in files:
        found = find(model, photo(name))
        print(f"{name}: {len(found)} objects")
        for row in found[:5]:
            print("  ", *row)
    if len(sys.argv) == 1:
        print("\nshapes")
        for text, shape in shapes(net):
            print(f"{text:31s} {shape}")
        count = lambda part: sum(p.numel() for p in part.parameters())
        spare = 12 * 300 * (256 + 4)                           # in the training, 13 groups of queries learn; only one is used afterwards
        print(f"\nbackbone {count(net.backbone[0].encoder):,}   projector {count(net.backbone[0].projector):,}   the rest {count(net) - count(net.backbone):,}   together {count(net):,}")
        print(f"of these, {spare:,} belong to extra queries that only help in the training")
        image, times = photo("street.jpg"), []
        for _ in range(8):
            t = time.perf_counter()
            find(model, image)
            times.append(time.perf_counter() - t)
        print(f"one photo: {np.median(times) * 1000:.0f} ms (different on every computer)")
