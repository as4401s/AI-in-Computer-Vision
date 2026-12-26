"""Read the structure of a small YOLO model: the shape after every block, and where its parameters are.

What it needs:   ultralytics, torch (no download: the network is built from its plan, without training)
What to expect:  one line per block for YOLO26n, and a table with YOLOv8n and YOLO11n, in a few seconds
"""
import torch
from ultralytics import YOLO

count = lambda block: sum(p.numel() for p in block.parameters())


def parts(name):
    """Parameters of the backbone, the neck and the head. The neck starts at the first Upsample layer."""
    layers = list(YOLO(name + ".yaml").model.model)
    neck = next(i for i, b in enumerate(layers) if type(b).__name__ == "Upsample")
    return [sum(map(count, layers[a:b])) for a, b in ((0, neck), (neck, len(layers) - 1), (len(layers) - 1, len(layers)))]


if __name__ == "__main__":
    model = YOLO("yolo26n.yaml").model.eval()                   # n means nano, the smallest version
    x, outputs = torch.zeros(1, 3, 640, 640), []
    print(f"{'input':>10s} {str(list(x.shape[1:])):>17s}")
    for i, block in enumerate(model.model[:-1]):
        sources = [block.f] if isinstance(block.f, int) else block.f
        inputs = [x if j == -1 else outputs[j] for j in sources]     # most blocks only read the block before
        x = block(inputs if len(inputs) > 1 else inputs[0])
        outputs.append(x)
        print(f"{i:2d} {type(block).__name__:>8s} {str(list(x.shape[1:])):>17s} {count(block):9,d}")
    print(f"23   Detect  reads blocks {model.model[-1].f}   {count(model.model[-1]):9,d}")

    print(f"\n{'':10s}{'backbone':>11s}{'neck':>11s}{'head':>11s}{'together':>11s}")
    for name in ("yolov8n", "yolo11n", "yolo26n"):
        p = parts(name)
        print(f"{name:10s}" + "".join(f"{v:11,d}" for v in p + [sum(p)]))
    head = YOLO("yolo26n.yaml").model.model[-1]
    boxes, names = count(head.one2one_cv2), count(head.one2one_cv3)
    print(f"\nYOLO26n has two heads with {boxes:,d} (box) + {names:,d} (name) = {boxes + names:,d} parameters each")
    print(f"with one head: {sum(parts('yolo26n')) - boxes - names:,d}")
