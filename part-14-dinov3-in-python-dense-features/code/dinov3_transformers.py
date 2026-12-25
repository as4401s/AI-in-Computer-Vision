"""The same tokens with Hugging Face Transformers, for DINOv3. From the documentation of the library. Not run by us!

What it does : loads DINOv3 ViT-S/16, prepares a photo, and returns one token for every patch
What it needs: torch, transformers (4.56 or newer), pillow. And your own yes to the licence of Meta: read the "DINOv3 License" on the page
               of the model at Hugging Face, accept it there with your account, and log in once with "hf auth login"
Run          : python code/dinov3_transformers.py            or with your own photo: python code/dinov3_transformers.py photo.jpg
"""
import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

photo = Image.open(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "data" / "dog.jpg").convert("RGB")

name = "facebook/dinov3-vits16-pretrain-lvd1689m"
processor = AutoImageProcessor.from_pretrained(name)      # makes the photo ready: size, colours, numbers around zero
model = AutoModel.from_pretrained(name)

inputs = processor(images=photo, return_tensors="pt")
with torch.no_grad():
    tokens = model(**inputs).last_hidden_state            # (1, tokens, 384)

patches = tokens[:, 5:]                                   # without the class token and the four registers
side = int(patches.shape[1] ** 0.5)
print("all tokens:", tuple(tokens.shape), "  as a map:", tuple(patches.view(side, side, -1).shape))
