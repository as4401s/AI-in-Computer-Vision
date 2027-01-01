"""
The car finder in 8 bits: are all nine cars still there?   (Video 54)

What it does:  searches the whole map of Video 52, 63 tiles with nine cars. First with 32 bits. Then with 8 bits, and for the calibration
               we show the network eight pieces of the map without any car. And then again, with eight training pictures with cars.
What it needs: onnxruntime, onnx, opencv-python, numpy, and cars.onnx from export_onnx.py.
Run:           python small_cars.py
What you see:  how big, how fast, and how many cars. The good version stays as cars_int8.onnx.
"""
import glob
import os
import time

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from small_nets import DATA
from speed import session


def sigmoid(v):
    return 1 / (1 + np.exp(-v))


def small(tile):
    """A tile of 1,280 pixels is made half as big, and its colours become numbers around zero, as in Video 52."""
    half = cv2.resize(tile, (640, 640), interpolation=cv2.INTER_AREA)
    return (half.astype(np.float32) / 255 - .45).transpose(2, 0, 1)[None]


def tiles(photo):
    rows, columns = ([*range(0, n - 1280, 1024), n - 1280] for n in photo.shape[:2])
    return [(x, y, photo[y:y + 1280, x:x + 1280]) for y in rows for x in columns]


class Examples(CalibrationDataReader):
    def __init__(self, parts):
        self.left = iter(parts)

    def get_next(self):
        p = next(self.left, None)
        return None if p is None else {"picture": p}


def cars(run, parts, threshold=.6):
    """All tops of the hills in the map of scores. The same car in two tiles counts once."""
    found, t = [], 0
    for x, y, tile in parts:
        p = small(tile)
        t0 = time.perf_counter()
        score = sigmoid(run.run(None, {"picture": p})[0][0, 0])
        t += time.perf_counter() - t0
        top = (score == cv2.dilate(score, np.ones((9, 9)))) & (score > threshold)
        found += [(float(score[j, i]), x + 8 * i + 4, y + 8 * j + 4) for j, i in zip(*np.where(top))]
    keep = []
    for c in sorted(found, reverse=True):
        if all(np.hypot(c[1] - k[1], c[2] - k[2]) > 60 for k in keep):
            keep.append(c)
    return keep, 1000 * t / len(parts)


def main():
    photo = cv2.imread(DATA + "/map.jpg")
    parts = tiles(photo)
    empty = [small(p[2]) for p in parts[::8]]                       # eight pieces of the map. There's no car on any of them
    full = [(cv2.imread(f).astype(np.float32) / 255 - .45).transpose(2, 0, 1)[None] for f in sorted(glob.glob(DATA + "/examples/*.jpg"))]
    big, ready, tiny = (os.path.join(DATA, n) for n in ("cars.onnx", "cars_ready.onnx", "cars_int8.onnx"))
    quant_pre_process(big, ready, skip_symbolic_shape=True)

    def show(what, name):
        found, ms = cars(session(name), parts)
        print(f"{what:32s}{os.path.getsize(os.path.join(DATA, name)) / 1e6:5.2f} MB, {ms:5.1f} ms per tile, {len(found)} cars: " + " ".join(f"{c[0]:.2f}" for c in found), flush=True)

    show("32 bits", "cars.onnx")
    for what, examples in (("8 bits, examples without cars", empty), ("8 bits, examples with cars", full)):
        quantize_static(ready, tiny,
                        Examples(examples),
                        quant_format=QuantFormat.QDQ,
                        per_channel=True,
                        calibrate_method=CalibrationMethod.MinMax,
                        activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8)
        show(what, "cars_int8.onnx")
    os.remove(ready)


if __name__ == "__main__":
    main()
