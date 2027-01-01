"""
From PyTorch to ONNX: one file that runs everywhere   (Video 54)

What it does:  takes the small car finder of Video 52, follows one picture through it with torch.export, and writes all steps into
               one file, cars.onnx. The size of the picture and the number of pictures stay open (dynamic axes).
               Then ONNX Runtime opens the file, and we check that both give the same answer.
What it needs: torch, onnx, onnxscript, onnxruntime, numpy.
Run:           python export_onnx.py
What you see:  the list of steps in the file, and the biggest difference between the two answers.
"""
import collections
import os

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.export import Dim

from small_nets import DATA, Cutter, Net, load, size


def main():
    net = load(Net(3, 5), "cars.pt")
    example = torch.zeros(2, 3, 640, 640)                       # two pictures, three colours, 640 x 640
    many, high, wide = (Dim(n, min=1, max=64) for n in ("many", "high", "wide"))
    shape = {"x": {0: many, 2: 32 * high, 3: 32 * wide}}        # these three may change later: dynamic axes
    program = torch.onnx.export(net, (example,), dynamo=True, dynamic_shapes=shape,
                                input_names=["picture"], output_names=["cars"])
    program.save(DATA + "/cars.onnx")

    name = DATA + "/cars.onnx"
    graph = onnx.load(name).graph
    print("steps in the file:", dict(collections.Counter(step.op_type for step in graph.node)))
    print("the input:", [d.dim_param or d.dim_value for d in graph.input[0].type.tensor_type.shape.dim])
    print(f"{size(net):,} numbers, {os.path.getsize(name) / 1e6:.1f} MB")

    runtime = ort.InferenceSession(name, providers=["CPUExecutionProvider"])
    for many, side in ((1, 640), (4, 320)):
        x = np.random.default_rng(0).normal(0, 1, (many, 3, side, side)).astype(np.float32)
        with torch.no_grad():
            a = net(torch.from_numpy(x)).numpy()
        b = runtime.run(None, {"picture": x})[0]
        print(f"{many} pictures of {side} x {side}: answer {b.shape}, biggest difference {np.abs(a - b).max():.6f}")

    # and the second network, the one that cuts out the exact shape of a car (serve.py needs it)
    cutter, how_many = load(Cutter(), "cutter.pt"), torch.export.Dim("how_many", min=1, max=64)
    torch.onnx.export(cutter, (torch.zeros(2, 3, 96, 96),), dynamo=True, dynamic_shapes={"x": {0: how_many}}, input_names=["picture"],
                      output_names=["shape"]).save(DATA + "/cutter.onnx")


if __name__ == "__main__":
    main()
