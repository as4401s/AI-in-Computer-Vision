"""
From 32 bits to 8 bits: smaller, faster, and almost as good   (Video 54)

What it does:  writes ResNet-18 or MobileNetV2 into an ONNX file, looks at 200 example pictures to choose the ranges (calibration),
               and then stores weights and values as whole numbers with 8 bits. At the end, we count how many pictures are still right.
What it needs: torch, torchvision, onnx, onnxscript, onnxruntime, pillow, and the folder imagenette2-320 (fast.ai, Apache 2.0, 340 MB).
Run:           python quantise.py FOLDER resnet18
               python quantise.py FOLDER mobilenet_v2
What you see:  size, time per picture and accuracy: with 32 bits, and with 8 bits in several ways.
"""
import glob
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import torch
import torchvision
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

CLASSES = {"n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
           "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888257": 701}        # their places among the 1,000 words
MEAN, STD = np.float32([.485, .456, .406]), np.float32([.229, .224, .225])
OUT = os.environ.get("OUT", ".")


def picture(name):
    """A photo, as the network knows it: the short side 256 pixels, the middle 224 x 224, and the usual colours."""
    p = Image.open(name).convert("RGB")
    k = 256 / min(p.size)
    p = p.resize((round(p.width * k), round(p.height * k)), Image.BILINEAR)
    x, y = (p.width - 224) // 2, (p.height - 224) // 2
    return ((np.asarray(p.crop((x, y, x + 224, y + 224)), np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)


class Examples(CalibrationDataReader):
    """Shows the calibration one picture after the other."""
    def __init__(self, names):
        self.left = iter(names)

    def get_next(self):
        name = next(self.left, None)
        return None if name is None else {"picture": picture(name)[None]}


def test(model, names, one=None):
    """How many are right, and how long does one picture take?"""
    runtime = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    right, t = 0, 0
    for name in names:
        x = picture(name)[None]
        t0 = time.perf_counter()
        answer = runtime.run(None, {"picture": x})[0]
        t += time.perf_counter() - t0
        right += int(answer.argmax()) == CLASSES[name.split(os.sep)[-2]]
    return right / len(names), t / len(names) * 1000


def main(folder, kind):
    learn = sorted(glob.glob(folder + "/train/*/*.JPEG"))
    examples = [learn[i] for i in np.random.default_rng(0).permutation(len(learn))[:200]]
    names = sorted(glob.glob(folder + "/val/*/*.JPEG"))[::int(os.environ.get("EVERY", 1))]
    net = getattr(torchvision.models, kind)(weights="IMAGENET1K_V1").eval()
    big, ready = f"{OUT}/{kind}.onnx", f"{OUT}/{kind}_ready.onnx"
    torch.onnx.export(net, (torch.zeros(1, 3, 224, 224),), dynamo=True, input_names=["picture"], output_names=["words"], verbose=False).save(big)
    quant_pre_process(big, ready)
    print(f"{kind}, {len(names)} test pictures", flush=True)
    show = lambda what, file: print("{:34s}{:6.1f} MB {:6.1f} % right {:6.1f} ms".format(what, os.path.getsize(file) / 1e6, *[v * k for v, k in zip(test(file, names), (100, 1))]), flush=True)
    show("32 bits", big)
    for what, method, each in (("8 bits, from min to max, one scale", CalibrationMethod.MinMax, False), ("8 bits, from min to max", CalibrationMethod.MinMax, True), ("8 bits, entropy", CalibrationMethod.Entropy, True)):
        small = f"{OUT}/{kind}_{method.name}_{int(each)}.onnx"
        quantize_static(ready, small, Examples(examples), quant_format=QuantFormat.QDQ, per_channel=each, calibrate_method=method,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, extra_options={"CalibMaxIntermediateOutputs": 7})     # saves memory
        show(what, small)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
