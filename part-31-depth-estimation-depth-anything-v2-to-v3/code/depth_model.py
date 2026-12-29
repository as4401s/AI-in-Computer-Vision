"""depth_model.py : Depth Anything V2, the small model (24.8 million parameters, Apache 2.0).

Two versions:
  relative : bigger number = nearer. The numbers have no unit.
  metric   : the answer is in metres. This one was trained further on drawn rooms.
"""
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODELS = {
    "relative": "depth-anything/Depth-Anything-V2-Small-hf",
    "metric": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf",
}


class Depth:
    def __init__(self, kind="relative"):
        self.prepare = AutoImageProcessor.from_pretrained(MODELS[kind])
        self.net = AutoModelForDepthEstimation.from_pretrained(MODELS[kind]).eval()

    @torch.no_grad()
    def __call__(self, picture):
        """One photo in, one number for every pixel out."""
        image = Image.fromarray(picture)
        answer = self.net(**self.prepare(images=image, return_tensors="pt")).predicted_depth
        size = picture.shape[:2]
        answer = torch.nn.functional.interpolate(answer[None], size=size, mode="bilinear")
        return answer[0, 0].numpy()
