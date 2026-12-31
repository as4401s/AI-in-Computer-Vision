"""Four bits for every number: NF4 and double quantisation, step by step (QLoRA, Dettmers and others, 2023).

A weight normally needs 32 or 16 bits. NF4 stores only the place in a list of 16 values, and that fits into 4 bits.
The weights are cut into blocks of 64. Every block has one scale: its largest weight. Double quantisation also stores these
scales with only 8 bits, 256 scales at a time.

What it needs:   numpy. For the test with a real layer also torch, safetensors and huggingface_hub (downloads 0.5 GB)
How to run it:   python four_bits.py          the worked example of the video
                 python four_bits.py real     a real layer of SmolVLM-256M: how large is the error, and how much memory do we save?
"""
import sys

import numpy as np

# the 16 values of NF4 (from the QLoRA paper, appendix E): close together near zero, because most weights are small
NF4 = np.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
                -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
                0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0])
EVEN = np.linspace(-1, 1, 16)                  # for comparison: 16 values with equal distances


def pack(block, values=NF4):
    """A block of weights becomes one scale and a place from 0 to 15 for every weight."""
    scale = np.abs(block).max()
    place = np.abs(block[:, None] / scale - values).argmin(1)
    return scale, place


def unpack(scale, place, values=NF4):
    """Back again: look up the value, times the scale."""
    return values[place] * scale


def double(scales, group=256):
    """Double quantisation: 256 scales share one average and one step, and every scale becomes a number from -127 to 127 (8 bits)."""
    out = []
    for k in range(0, len(scales), group):
        s = scales[k:k + group]
        middle, step = s.mean(), np.abs(s - s.mean()).max() / 127 + 1e-12
        out.append(np.round((s - middle) / step) * step + middle)
    return np.concatenate(out)


def bits(blocks=64, twice=True):
    """Bits per weight: 4 for the place, and its share of the scale."""
    return 4 + (8 / blocks + 32 / (blocks * 256) if twice else 32 / blocks)


def example():
    block = np.array([.02, -.30, .11, .05])
    scale, place = pack(block)
    print("weights           ", block)
    print("scale (the largest)", scale)
    print("weights / scale   ", np.round(block / scale, 2))
    print("nearest NF4 value ", np.round(NF4[place], 2), "  at place", place)
    print("back again        ", np.round(unpack(scale, place), 3))
    print("bits per weight: 4 + 32/64 =", bits(twice=False), "  with double quantisation 4 + 8/64 + 32/(64 x 256) =", round(bits(), 3))
    for name, n in (("our small model, language part", 134.6e6), ("a model with 2 billion numbers", 2e9), ("a model with 7 billion numbers", 7e9)):
        print(f"{name:32s} 32 bits {n * 4 / 1e9:5.1f} GB   16 bits {n * 2 / 1e9:5.1f} GB   NF4 {n * bits() / 8 / 1e9:4.2f} GB")


def real():
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    weights = load_file(hf_hub_download("HuggingFaceTB/SmolVLM-256M-Instruct", "model.safetensors"))
    w = weights["model.connector.modality_projection.proj.weight"].float().numpy()
    print("the connector:", w.shape, "=", w.size, "numbers, average", round(float(w.mean()), 4), "spread", round(float(w.std()), 4))
    b = w.reshape(-1, 64)
    s = np.abs(b).max(1)
    for name, values, scales in (("16 equal steps", EVEN, s), ("NF4", NF4, s), ("NF4, double", NF4, double(s))):
        err = 0
        for k in range(0, len(b), 4096):
            q = values[np.abs(b[k:k + 4096, :, None] / s[k:k + 4096, None, None] - values).argmin(2)] * scales[k:k + 4096, None]
            err += ((q - b[k:k + 4096]) ** 2).sum()
        print(f"{name:16s} average error {np.sqrt(err / w.size) / w.std() * 100:5.2f} % of the spread")
    print(f"memory: 32 bits {w.size * 4 / 1e6:.1f} MB, 4 bits with double quantisation {w.size * bits() / 8 / 1e6:.1f} MB")


if __name__ == "__main__":
    real() if sys.argv[1:] == ["real"] else example()
