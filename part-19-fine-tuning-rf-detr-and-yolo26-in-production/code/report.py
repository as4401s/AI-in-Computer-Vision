"""The whole report: marks, sizes, mistakes and certainty for all detectors, in the known warehouses and in the new one.

What it needs:   numpy, and the answers from detect.py
What to expect:  some tables, and data/results/report.json with all numbers
"""
import json
import numpy as np
from calibration import answers_and_truth, best_temperature, best_two_numbers, bins, cool, ece, two_numbers
from loco_tools import DATA, NAMES
from measures import found_by_size, load, marks
from tide import report

TITLES = {"yolo26n": "YOLO26 Nano", "yolo26n_plain": "YOLO26 Nano, no augmentation", "rfdetr": "RF-DETR Nano"}

if __name__ == "__main__":
    out = {}
    for detector, title in TITLES.items():
        if not (DATA / f"results/{detector}.json").exists():
            continue
        print(title)
        val = answers_and_truth(*load(detector, "val"))
        t, two = best_temperature(*val), best_two_numbers(*val)
        out[detector] = dict(temperature=t, two_numbers=two)
        for part in ("val", "test_same", "test_new"):
            data = load(detector, part)
            ap = marks(*data)
            sizes = found_by_size(*data)
            before, errors = report(*data)
            sure, right = answers_and_truth(*data)
            out[detector][part] = dict(ap=ap.round(4).tolist(), map=ap.mean(), map50=ap[:, 0].mean(), sizes=sizes, errors=errors, answers=len(sure),
                                       ece=[ece(s, right) for s in (sure, cool(sure, t), two_numbers(sure, *two))],
                                       bins=[bins(s, right) for s in (sure, cool(sure, t), two_numbers(sure, *two))])
            print(f"   {part:10s} mAP 50 to 95: {ap.mean():.3f}   mAP 50: {ap[:, 0].mean():.3f}   "
                  + "   ".join(f"{name} {100 * a:.0f}" for name, a in zip(NAMES, ap[:, 0])))
            print(f"   {'':10s} found: " + "   ".join(f"{s} {100 * f / n:.0f} %" for s, (f, n) in sizes.items())
                  + "      cost: " + "   ".join(f"{e} {g:.3f}" for e, (_, g) in errors.items()))
            print(f"   {'':10s} calibration error {ece(sure, right):.3f}, with temperature {t:.2f}: {ece(cool(sure, t), right):.3f}, "
                  f"with two numbers: {ece(two_numbers(sure, *two), right):.3f}")
    (DATA / "results/report.json").write_text(json.dumps(out, indent=1))
