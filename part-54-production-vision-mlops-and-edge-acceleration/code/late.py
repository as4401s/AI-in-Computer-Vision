"""
Late eyes: how often does our drone get through the wood when the network is slow?   (Video 54)

What it does:  the wood and the drone of Video 52. But now, the picture is old when the answer comes: the network needs some time,
               and in this time, the drone flies on with the old command. We try the depth network with 32 bits and with 8 bits.
What it needs: the packages of Video 52 (mujoco, torch, transformers), onnxruntime, onnx, opencv-python, numpy.
Run:           python late.py make                     (writes depth.onnx and depth_int8.onnx, and measures the time for one picture)
               python late.py depth.onnx      242 6 0-20    (file, milliseconds, metres per second, woods)
               python late.py depth_int8.onnx 131 6 0-20
What you see:  for every wood: through, or a tree.
"""
import os
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

import fly_wood as w
from small_nets import DATA


def eyes(name):
    o = ort.SessionOptions()
    o.intra_op_num_threads = int(os.environ.get("THREADS", 2))
    run = ort.InferenceSession(os.path.join(DATA, name), o, providers=["CPUExecutionProvider"])

    def depth(picture):
        x = (picture.astype(np.float32) / 255 - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        return cv2.resize(run.run(None, {"picture": x.transpose(2, 0, 1)[None]})[0][0], (w.W, w.H))
    return depth


def make():
    """The depth network of Video 52 as ONNX, and then with 8 bits. Here, only the big multiplications get 8 bits,
    and the range of the values is measured again for every picture (dynamic quantisation). So we need no calibration."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from transformers import AutoModelForDepthEstimation
    net = AutoModelForDepthEstimation.from_pretrained(os.environ.get("DEPTH", "depth-anything/Depth-Anything-V2-Small-hf")).eval()

    class Only(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = net

        def forward(self, x):
            return self.net(pixel_values=x).predicted_depth

    big, ready, small = (os.path.join(DATA, n) for n in ("depth.onnx", "depth_ready.onnx", "depth_int8.onnx"))
    torch.onnx.export(Only().eval(), (torch.zeros(1, 3, w.H, w.W),), dynamo=True, input_names=["picture"], output_names=["depth"], verbose=False).save(big)
    quant_pre_process(big, ready, skip_symbolic_shape=True)
    quantize_dynamic(ready, small, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul"], per_channel=True)
    os.remove(ready)
    T = w.wood(40)
    picture = w.Camera(w.model(T, 40)).picture(0, 0, 0)
    answers = []
    for name in (big, small):
        see, t = eyes(name), []
        for _ in range(20):
            t0 = time.perf_counter()
            answer = see(picture)
            t.append(time.perf_counter() - t0)
        answers.append(answer)
        print(f"{os.path.basename(name):18s}{os.path.getsize(name) / 1e6:6.1f} MB {1000 * np.median(t[5:]):6.0f} ms per picture")
    print(f"difference: {100 * np.abs(answers[0] - answers[1]).mean() / answers[0].mean():.1f} %")


def flight(seed, see, late, fast, length=60):
    """late: seconds from the picture to the command. The next picture is taken when the network is free again."""
    T = w.wood(seed)
    camera = w.Camera(w.model(T, seed))
    x = y = yaw = t = 0.
    spin, speed, path = 0., fast * .3, []                       # the first command isn't there yet: fly slowly
    while x < length and t < 60:
        a, free = w.steer(w.in_metres(see(camera.picture(x, y, yaw))), yaw, np.arctan2(-y, max(12, length - x)))
        for _ in range(10):                                     # the network is still working, and the drone flies on
            dt = late / 10
            yaw += spin * dt; x += speed * np.cos(yaw) * dt; y += speed * np.sin(yaw) * dt; t += dt
            path.append((round(t, 3), round(x, 2), round(y, 2), round(yaw, 3)))
            if (np.hypot(T[:, 0] - x, T[:, 1] - y) - T[:, 2]).min() < .3:
                return False, x, t, path
        speed = fast * np.clip((free - .8) / max(4, 1.4 * fast * .5), .15, 1)
        spin = np.clip(-a * 3., -1.3, 1.3)
    return x >= length, x, t, path


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make()
    else:
        see, late, fast = eyes(sys.argv[1]), float(sys.argv[2]) / 1000, float(sys.argv[3])
        first, last = map(int, sys.argv[4].split("-"))
        good = 0
        for seed in range(first, last):
            ok, x, t, path = flight(seed, see, late, fast)
            good += ok
            print("wood", seed, "through" if ok else "hit a tree", f"after {x:.0f} metres and {t:.1f} seconds", flush=True)
        print(f"{sys.argv[1]}, {1000 * late:.0f} ms late, {fast:g} metres per second: {good} of {last - first}")
