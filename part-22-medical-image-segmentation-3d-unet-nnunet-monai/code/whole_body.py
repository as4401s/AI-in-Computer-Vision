"""104 names in one CT scan: the whole-body network of the MONAI model zoo, with a sliding window.

What it needs:   torch, monai, nibabel, numpy; the network (75 MB) and one CT scan are fetched in the first run
What to expect:  the names that it finds, Dice and HD95 against the outlines of the TotalSegmentator dataset,
                 and what happens if the scan has thick slices or lies the wrong way round

The scan: TotalSegmentator dataset v2.0.1, subject s1404, Jakob Wasserthal, University Hospital Basel, CC BY 4.0.
Unpack this subject into data/s1404 (https://zenodo.org/records/10047263).
"""
import json
import pathlib
import sys
import time
import urllib.request

import nibabel as nib
import numpy as np
import torch
from monai import transforms as T
from monai.data import MetaTensor
from monai.metrics import compute_dice, compute_hausdorff_distance
from monai.networks.nets import SegResNet

DATA = pathlib.Path(__file__).resolve().parent.parent / "data"
ZOO = "https://huggingface.co/MONAI/wholeBody_ct_segmentation/resolve/main/"
torch.set_grad_enabled(False)


def network(fine=True):
    """SegResNet: a U-Net with residual blocks. One set of weights for voxels of 1.5 mm, and one for 3 mm."""
    weights = "model.pt" if fine else "model_lowres.pt"
    for name in ("models/" + weights, "configs/metadata.json"):
        path = DATA / name.split("/")[1]
        if not path.exists():
            urllib.request.urlretrieve(ZOO + name, path)
    net = SegResNet(spatial_dims=3, in_channels=1, out_channels=105, init_filters=32,
                    blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1), dropout_prob=0.2)
    net.load_state_dict(torch.load(DATA / weights, map_location="cpu", weights_only=True))
    meta = json.load(open(DATA / "metadata.json"))
    names = meta["network_data_format"]["outputs"]["pred"]["channel_def"]
    return net.eval(), [names[str(i)] for i in range(105)]


def look(net, scan, mm, middle=64, rim=16):
    """Prepare the scan, move a window of 96 voxels over it, and take the best name for every voxel.

    104 certainty maps of a whole body do not fit into the memory of a small computer. So we keep only the names,
    and from every window only the middle: there the network sees the surroundings on all sides."""
    line = T.Compose([T.Spacing(pixdim=(mm, mm, mm), mode="bilinear"),
                      T.NormalizeIntensity(nonzero=True), T.ScaleIntensity(minv=-1, maxv=1)])
    x = line(scan)[None].as_tensor()
    size = x.shape[2:]
    fill = [p for n in reversed(size) for p in (rim, rim + -n % middle)]
    x = torch.nn.functional.pad(x, fill, mode="replicate")
    answer = np.zeros([n + -n % middle for n in size], np.uint8)
    for a, b, c in np.ndindex(*[n // middle for n in answer.shape]):
        a, b, c = a * middle, b * middle, c * middle
        window = x[:, :, a:a + 96, b:b + 96, c:c + 96]
        names = net(window).argmax(1)[0, rim:-rim, rim:-rim, rim:-rim]
        answer[a:a + middle, b:b + middle, c:c + middle] = names.numpy()
    return answer[:size[0], :size[1], :size[2]]


def compare(answer, truth, names, mm):
    """Dice and HD95 for every organ that we have an outline of."""
    rows = {}
    for organ, mask in truth.items():
        ids = [i for i, n in enumerate(names) if n == organ or (organ == "heart" and n.startswith("heart"))]
        a, t = [torch.tensor(v)[None, None].float() for v in (np.isin(answer, ids), mask)]
        rows[organ] = (compute_dice(a, t).item(), compute_hausdorff_distance(a, t, percentile=95, spacing=mm).item())
    return rows


if __name__ == "__main__":
    load = T.Compose([T.LoadImage(ensure_channel_first=True), T.Orientation("RAS", labels=None)])
    scan = load(DATA / "s1404/ct.nii.gz")
    files = sorted((DATA / "s1404/segmentations").glob("*.gz"))
    few = T.Spacing(pixdim=(1.5, 1.5, 6), mode="nearest")(scan.clone())      # only every fourth slice is left
    thick = T.ResampleToMatch(mode="bilinear")(few, img_dst=scan)            # and new slices in between
    bricks = MetaTensor(few.as_tensor(), affine=scan.affine)                 # we forget that the slices are thick
    turned = scan.clone()
    turned[:] = torch.flip(scan, (3,))                       # head and feet are exchanged, and nobody has noticed
    tests = [("voxels of 1.5 mm", scan, 1.5), ("voxels of 3 mm", scan, 3.0),
             ("slices of 6 mm", thick, 1.5), ("6 mm, not resampled", bricks, 1.5), ("upside down", turned, 1.5)]
    for what, s, mm in tests:
        if len(sys.argv) > 1 and what not in sys.argv[1:]:    # for example: whole_body.py "upside down"
            continue
        net, names = network(fine=mm == 1.5)
        t0 = time.time()
        answer = look(net, s, mm)
        took = time.time() - t0
        near = T.Spacing(pixdim=(mm, mm, mm), mode="nearest")
        truth = {f.name[:-7]: near(load(f))[0].numpy() > 0 for f in files}
        if what == "upside down":
            truth = {k: v[:, :, ::-1].copy() for k, v in truth.items()}
        gap = mm
        if what == "6 mm, not resampled":
            truth, gap = {k: v[:, :, ::4] for k, v in truth.items()}, (1.5, 1.5, 6.0)
        rows = compare(answer, truth, names, gap)
        np.savez_compressed(DATA / f"results/whole_{what.replace(',', '').replace(' ', '_')}.npz", answer=answer)
        print(f"\n{what}: {took:.0f} s, {len(np.unique(answer)) - 1} of {len(names) - 1} names found, "
              f"mean Dice {np.mean([r[0] for r in rows.values()]):.3f}")
        for k, (d, h) in rows.items():
            print(f"   {k:30s} Dice {d:.3f}   HD95 {h:5.1f} mm")
