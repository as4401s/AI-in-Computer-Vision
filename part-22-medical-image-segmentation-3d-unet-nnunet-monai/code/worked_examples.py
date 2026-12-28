"""Every small number that the video calculates by hand.

What it needs:   numpy
What to expect:  ten short examples, in the order of the video
"""
import numpy as np


def title(n, text):
    """Prints the headline of one example."""
    print(f"{n}. {text}")


def dice(truth, answer):
    """Two times the shared part, divided by both parts together."""
    return 2 * (truth & answer).sum() / (truth.sum() + answer.sum())


if __name__ == "__main__":
    title(1, "A scan is a block: how many voxels, and how much memory for one single step?")
    voxels = 512 * 512 * 300
    print(f"   512 x 512 x 300 = {voxels:,} voxels")
    print(f"   32 channels, 4 bytes each: {voxels * 32 * 4 / 1e9:.1f} GB")
    steps = sum((2 if f == 3 else 4) * voxels / 8 ** f * 32 * 2 ** f * 4 for f in range(4))
    print(f"   all steps of a 3D U-Net with 32, 64, 128 and 256 channels, two on every floor, down and up: {steps / 1e9:.0f} GB")
    print(f"   one patch of 96 x 96 x 96: {96 ** 3:,} voxels, {96 ** 3 * 32 * 4 / 1e6:.0f} MB")

    title(2, "Weights of one convolution from 32 to 64 channels")
    print(f"   flat: (3 x 3 x 32 + 1) x 64 = {(9 * 32 + 1) * 64:,}     block: (3 x 3 x 3 x 32 + 1) x 64 = {(27 * 32 + 1) * 64:,}")

    title(3, "Sliding window in one direction: 200 places, window 96, half of it is shared")
    step = 48
    starts = [min(s, 200 - 96) for s in range(0, 200 - 96 + step, step)]
    print(f"   the windows begin at {starts}: {len(starts)} windows, in three directions {len(starts) ** 3}")

    title(4, "Anisotropy: a ball of 10 mm in a scan with 0.8 mm pixels and slices of 5 mm")
    print(f"   {10 / .8:.1f} pixels wide, but only {10 / 5:.0f} slices high")
    a, b = 40.0, 100.0
    print(f"   a new slice in the middle between {a:.0f} and {b:.0f}: 0.5 x {a:.0f} + 0.5 x {b:.0f} = {(a + b) / 2:.0f}")
    print(f"   the same with names, 1 = spleen and 5 = liver: ({1} + {5}) / 2 = {(1 + 5) / 2:.0f} = left kidney, nonsense!")
    print("   so for names, always take the nearest slice")

    title(5, "A lazy network: 1,000 voxels, 10 of them are tumour, and the answer is always 'no'")
    truth, answer = np.arange(1000) < 10, np.zeros(1000, bool)
    print(f"   right voxels {(truth == answer).mean():.0%}, Dice {dice(truth, answer):.2f}")

    title(6, "Dice and IoU for the outline of video 21: 40 shared, 10 only in the answer, 10 only in the truth")
    print(f"   Dice = 2 x 40 / (50 + 50) = {80 / 100:.2f}     IoU = 40 / 60 = {40 / 60:.2f}")

    title(7, "The loss: Dice and cross-entropy for four voxels")
    p, t = np.array([.9, .6, .2, .1]), np.array([1, 1, 0, 0])
    d = 1 - 2 * (p * t).sum() / (p.sum() + t.sum())
    ce = -np.log(np.where(t == 1, p, 1 - p)).mean()
    print(f"   Dice part: 1 - 2 x {(p * t).sum():.1f} / ({p.sum():.1f} + {t.sum()}) = {d:.2f}")
    print(f"   cross-entropy part: {ce:.2f}     together: {d + ce:.2f}")

    title(8, "HD95: twenty distances between two outlines, in millimetres")
    dist = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 12])
    print(f"   the largest one: {dist.max()} mm     without the worst 5 percent: {np.sort(dist)[:19].max()} mm")

    title(9, "Three networks look at one voxel: do they agree?")
    for v in ([.95, .9, .97], [.9, .5, .2]):
        print(f"   {v}: mean {np.mean(v):.2f}, spread {np.std(v):.2f}")

    title(10, "Pause and try: 20 voxels are shared, the truth has 50 voxels, the answer has 30")
    print(f"   Dice = 2 x 20 / (50 + 30) = {40 / 80:.2f}")
