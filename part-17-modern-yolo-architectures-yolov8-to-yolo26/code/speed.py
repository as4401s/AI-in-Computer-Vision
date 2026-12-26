"""How long does the clean-up take? YOLO26 with its first head and NMS, and with its second head and no NMS.

What it needs:   the packages of code/yolo_tools.py
What to expect:  a table for four photos, after about one minute. The times are different on every computer
Good to know:    today the package uses the first head and NMS, if you say nothing. nms=False switches to the second head
"""
import statistics
import torch
from ultralytics import YOLO
from yolo_tools import photo

if __name__ == "__main__":
    torch.set_num_threads(2)
    print("milliseconds (middle value of 15 runs), all boxes with a score above 0.001, as in a benchmark")
    print(f"{'photo':14s}{'network':>9s}{'with NMS':>10s}{'without':>9s}")
    for name in ("road.jpg", "zebras.jpg", "luggage.jpg", "street.jpg"):
        image, line = photo(name), []
        for nms in (True, False):
            model = YOLO("yolo26n.pt")
            runs = [model.predict(image, conf=.001, nms=nms, verbose=False)[0].speed for _ in range(18)][3:]
            line.append([statistics.median(r[k] for r in runs) for k in ("inference", "postprocess")])
        print(f"{name:14s}{line[0][0]:9.0f}{line[0][1]:10.2f}{line[1][1]:9.2f}")
