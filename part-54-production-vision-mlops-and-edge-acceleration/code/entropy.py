"""
Where should the ruler end? Calibration with entropy, step by step   (Video 54)

What it does:  shows eight training pictures with cars to our car finder, and collects all values that come out of its second layer.
               Then it tries many ends for the ruler. Every time: how different are the rounded values from the real ones?
               This difference is called KL divergence, or relative entropy. The end with the smallest difference wins.
What it needs: onnx, onnxruntime, opencv-python, numpy, and cars.onnx from export_onnx.py.
Run:           python entropy.py
"""
import glob
import os

import cv2
import numpy as np
import onnx
import onnxruntime as ort

from small_nets import DATA

LINES = 256


def values(layer=1):
    """All values behind one ReLU of the network, for eight pictures."""
    g = onnx.load(os.path.join(DATA, "cars.onnx"))
    name = [n.output[0] for n in g.graph.node if n.op_type == "Relu"][layer]
    g.graph.output.append(onnx.helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, None))
    net = ort.InferenceSession(g.SerializeToString(), providers=["CPUExecutionProvider"])
    pictures = [(cv2.imread(f).astype(np.float32) / 255 - .45).transpose(2, 0, 1)[None] for f in sorted(glob.glob(DATA + "/examples/*.jpg"))]
    return np.concatenate([net.run([name], {"picture": p})[0].ravel() for p in pictures])


def difference(h, end):
    """h: how many values are in each of the small boxes. We cut behind box number 'end', and we round to 256 lines."""
    p = h[:end].astype(float).copy()
    p[-1] += h[end:].sum()                                      # everything behind the end lands on the last line
    q = np.zeros(end)
    edges = np.linspace(0, end, LINES + 1).round().astype(int)
    for a, b in zip(edges[:-1], edges[1:]):                     # one line of the ruler: all its boxes look the same now
        full = h[a:b] > 0
        if full.any():
            q[a:b][full] = h[a:b].sum() / full.sum()
    p, q = p / p.sum(), q / q.sum()
    both = (p > 0) & (q > 0)
    return float((p[both] * np.log(p[both] / q[both])).sum())


def main():
    v = values()
    v = v[v > 0]                                                # exactly zero is always right, so it doesn't count
    top = v.max()
    h, _ = np.histogram(v, 4096, (0, top))
    ends = np.arange(LINES * 2, 4097, 32)
    d = [difference(h, e) for e in ends]
    best = ends[int(np.argmin(d))] / 4096 * top
    print(f"{len(v):,} values. The biggest one: {top:.1f}. And {np.mean(v < 5):.2%} are smaller than 5")
    print(f"the best end: {best:.1f}. Only {int((v > best).sum()):,} values are cut off")
    print(f"one step with the biggest value: {top / 255:.3f}, and with the best end: {best / 255:.3f}")
    return v, top, h, ends, d, best


if __name__ == "__main__":
    main()
