"""What happens to one photo, from hundreds of thousands of guesses to a few boxes.

What it needs:   torch, torchvision, pillow (and code/detectors.py, code/nms.py)
What to expect:  a table per detector, after about 20 seconds
Try your own:    python code/one_photo.py my_photo.jpg
"""
import sys
import time
import torch
from detectors import BUILD, NAMES, load, photo
from nms import greedy_nms


@torch.no_grad()
def raw_boxes(name, model, x, minimum=.05):
    """All boxes with a score above the minimum, before any clean-up: boxes, scores, class numbers."""
    if name == "Faster R-CNN":
        model.roi_heads.nms_thresh, model.roi_heads.detections_per_img, model.roi_heads.score_thresh = 1.1, 10 ** 6, minimum
    else:
        model.nms_thresh, model.detections_per_img, model.score_thresh, model.topk_candidates = 1.1, 10 ** 6, minimum, 10 ** 6
    out = model([x])[0]
    return out["boxes"], out["scores"], out["labels"]


def clean_up(boxes, scores, labels, threshold=.5):
    """Greedy non-maximum suppression, for every class on its own. Returns the places of the kept boxes, best first."""
    keep = [torch.where(labels == c)[0][greedy_nms(boxes[labels == c], scores[labels == c], threshold)] for c in labels.unique()]
    keep = torch.cat(keep) if keep else torch.zeros(0, dtype=torch.long)
    return keep[scores[keep].argsort(descending=True)]


if __name__ == "__main__":
    x = photo(sys.argv[1] if len(sys.argv) > 1 else "street.jpg")
    for name in BUILD:
        model = load(name)
        start = time.perf_counter()
        boxes, scores, labels = raw_boxes(name, model, x)
        middle = time.perf_counter()
        keep = clean_up(boxes, scores, labels)
        sure = keep[scores[keep] > .5]
        found = [NAMES[i] for i in labels[sure]]
        print(f"{name}: {len(boxes):,d} boxes with a score above 0.05, {len(keep)} after non-maximum suppression, {len(sure)} with a score above 0.5")
        print("  " + ", ".join(f"{found.count(n)} {n}" for n in sorted(set(found), key=lambda n: -found.count(n))), f"| network {middle - start:.1f} s, clean-up {1000 * (time.perf_counter() - middle):.0f} ms")
