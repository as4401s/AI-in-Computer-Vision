"""A tiny planner: looks at a data set and chooses the settings, with the published rules of nnU-Net.

What it needs:   numpy, nibabel, and the scans (hippocampus.py fetches them)
What to expect:  the fingerprint of the data set, and the plan: spacing, patch size, number of floors
"""
import nibabel as nib
import numpy as np

from hippocampus import lists


def target_spacing(spacings, sizes):
    """The middle spacing of all scans. If one direction is much coarser, take a finer value for this direction."""
    target = np.median(spacings, 0)
    size = np.median(sizes, 0)
    worst = target.argmax()
    others = np.delete(np.arange(3), worst)
    if target[worst] > 3 * target[others].max() and size[worst] * 3 < size[others].min():
        target[worst] = np.percentile(np.array(spacings)[:, worst], 10)
    return target


def floors(patch, spacing):
    """How often can we make the map half as large? Not below 4 places, and coarse directions have to wait."""
    patch, spacing, strides = np.array(patch), np.array(spacing, float), []
    while True:
        go = (patch / 2 >= 4) & (spacing < 2 * spacing.min())                # a coarse direction has to wait
        if not go.any() or len(strides) == 5:
            return strides
        step = np.where(go, 2, 1)
        patch, spacing = np.ceil(patch / step), spacing * step
        strides.append(step.tolist())


def plan(spacings, sizes):
    """From the fingerprint to the plan."""
    target = target_spacing(spacings, sizes)
    shape = np.round(np.median(np.array(sizes) * spacings / target, 0)).astype(int)
    strides = floors(shape, target)
    divide = np.prod(strides, 0)
    patch = (np.ceil(shape / divide) * divide).astype(int)                   # must be divisible by the pooling
    return target, shape, patch, strides


if __name__ == "__main__":
    train, test = lists()
    sizes, spacings, share = [], [], []
    for r in train + test:
        scan = nib.load(r["image"])
        sizes.append(scan.shape)
        spacings.append(scan.header.get_zooms()[:3])
        share.append((np.asarray(nib.load(r["label"]).dataobj) > 0).mean())
    print(f"fingerprint: {len(sizes)} scans, middle size {np.median(sizes, 0).round().astype(int).tolist()}, "
          f"spacing {np.median(spacings, 0).tolist()} mm, {100 * np.mean(share):.1f} % of the voxels are hippocampus")
    target, shape, patch, strides = plan(spacings, sizes)
    print(f"plan:        spacing {target.tolist()} mm, patch {patch.tolist()}, {len(strides)} times half as large")
    print("published:   spacing [1, 1, 1] mm, patch [40, 56, 40], 3 times half as large (nnU-Net, table F.7)")
    thick = np.tile([5.0, 0.8, 0.8], (10, 1))
    target, shape, patch, strides = plan(thick, np.tile([60, 512, 512], (10, 1)))
    print(f"thick slices of 5 mm: the first steps are {strides[:4]}")
