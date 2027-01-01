"""
How fast is it really? Latency and throughput of our car finder   (Video 54)

What it does:  runs the same small network in several ways: with PyTorch, with ONNX Runtime without any tricks, with its tricks
               (fused layers), and with 8 bits. Then it gives the fastest one 1, 2, 4, 8 and 16 pictures at once.
What it needs: torch, onnxruntime, opencv-python, numpy, and the files that export_onnx.py and small_cars.py have written.
Run:           python speed.py
What you see:  milliseconds per picture (latency) and pictures per second (throughput). Close all other programs before you measure.
"""
import os
import time

import numpy as np
import onnxruntime as ort
import torch

from small_nets import DATA, Net, load

THREADS = int(os.environ.get("THREADS", 2))                 # a small computer on a drone doesn't have many


def session(name, tricks=True):
    o = ort.SessionOptions()
    o.intra_op_num_threads = THREADS
    o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL if tricks else ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(os.path.join(DATA, name), o, providers=["CPUExecutionProvider"])


def clock(f, warm=5, times=40):
    """The middle one of many measurements. The first ones don't count: the computer has to warm up."""
    for _ in range(warm):
        f()
    t = []
    for _ in range(times):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t)), 1000 * float(np.percentile(t, 99))


def main():
    torch.set_num_threads(THREADS)
    x = np.random.default_rng(0).normal(0, 1, (1, 3, 640, 640)).astype(np.float32)
    net = load(Net(3, 5), "cars.pt")

    def python():
        with torch.inference_mode():
            net(torch.from_numpy(x))

    ways = [("PyTorch", python)]
    for what, name, tricks in (("ONNX Runtime, no tricks", "cars.onnx", False), ("ONNX Runtime", "cars.onnx", True), ("ONNX Runtime, 8 bits", "cars_int8.onnx", True)):
        s = session(name, tricks)
        ways.append((what, lambda s=s: s.run(None, {"picture": x})))
    for what, f in ways:
        middle, slow = clock(f)
        print(f"{what:26s}{middle:7.1f} ms, the slowest 1 of 100: {slow:.1f} ms. At 10 metres per second, that's {middle / 100:.2f} metres", flush=True)
    s = session("cars_int8.onnx")
    for many in (1, 2, 4, 8, 16):
        p = np.repeat(x, many, 0)
        middle, _ = clock(lambda: s.run(None, {"picture": p}), 2, 12)
        print(f"{many:3d} at once: {middle:7.1f} ms until all are ready, {1000 * many / middle:6.1f} pictures per second", flush=True)


if __name__ == "__main__":
    main()
