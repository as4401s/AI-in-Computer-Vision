"""Why does the clean-up take a different time for every photo? The network does the same work each time, NMS doesn't.

What it does:    RetinaNet on four photos. We measure the network and the clean-up on their own.
What it needs:   torch, torchvision, pillow
What to expect:  one line per photo after about 30 seconds. Your times will be different, the pattern will be the same.
"""
import time
import torch
from torchvision.ops import batched_nms
from detectors import load, photo
from one_photo import raw_boxes

if __name__ == "__main__":
    model = load("RetinaNet")
    raw_boxes("RetinaNet", model, photo("road.jpg"))                       # the first run is always slow, so we don't count it
    for name in ("road.jpg", "zebras.jpg", "luggage.jpg", "street.jpg"):
        x = photo(name)
        torch.set_num_threads(2)
        start = time.perf_counter()
        boxes, scores, labels = raw_boxes("RetinaNet", model, x)
        network = time.perf_counter() - start
        torch.set_num_threads(1)
        times = []
        for _ in range(7):
            start = time.perf_counter()
            kept = batched_nms(boxes, scores, labels, .5)
            times.append(time.perf_counter() - start)
        print(f"{name:12s} network {network:4.1f} s, {len(boxes):6,d} boxes go into the clean-up, it needs {1000 * sorted(times)[3]:7.2f} ms and keeps {len(kept):,d}")
